#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Q31 filter exactness regression (arm_fir_q31, arm_fir_decimate_q31, arm_fir_interpolate_q31,
arm_biquad_cascade_df1_q31) on Corstone-300 (M55).

Expected outputs are the scalar paths' arithmetic in Python integers: each 2.62 product is added exactly into a
64-bit accumulator that wraps, the sum is shifted right (by 31, or 31 - postShift for the biquad) and the
(q31_t) cast keeps its low 32 bits. Every case makes two calls on one instance, so the state carried between
calls is checked as well. The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with
an Arm GNU toolchain. Two images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve,
the plain C paths); each must pass, which checks this model against the scalar path too. For the negative control, pass unmodified upstream copies of the kernels through --source; each replaces the
checkout's file of the same name and must make the run fail.
A control that replaces the biquad leaves out its blockSize < 2 cases, where the upstream Helium biquad never
returns (see control_rows).
"""
import argparse
import os
import random
import re
import subprocess
from pathlib import Path

FI = 'FilteringFunctions/'
KERNELS = [FI + f for f in ('arm_fir_q31.c', 'arm_fir_decimate_q31.c', 'arm_fir_interpolate_q31.c',
                            'arm_biquad_cascade_df1_q31.c')]
INITS = [FI + f for f in ('arm_fir_init_q31.c', 'arm_fir_decimate_init_q31.c', 'arm_fir_interpolate_init_q31.c',
                          'arm_biquad_cascade_df1_init_q31.c')]
INT_MIN, INT_MAX = -2**31, 2**31 - 1
POOL, CPOOL = 160, 96
EDGES = [INT_MIN, INT_MAX, INT_MIN + 1, INT_MAX - 1, -1, 0, 1, 0x40000000, -0x40000000, 0x7F, -0x80]
# Values whose products leave bits 0-30 of the sum next to a carry into bit 31, where rounding the running sum at
# bit 8 (vrmlaldavh) changes the result: for example 1 * 0x7FFFFF80 is 0 after >> 31, but 1 after rounding.
BOUNDARY = [1, -1, 2, -2, 3, 0x7FFFFF80, INT_MAX, -0x7FFFFF80, INT_MIN, 0x40000000, 0x00800000, 0x7F, 0x80, 0xFF,
            0x3FFFFFC0, -0x3FFFFFC0, 0x01000001, 0x00FFFFFF]

FIR_TAPS = (1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29, 31, 32, 33, 40)
FIR_SIZES = (1, 2, 3, 4, 5, 7, 8, 31, 32, 33, 34, 35)
DEC_TAPS = (1, 2, 3, 4, 5, 7, 8, 13, 16, 29)
DEC_FACTORS = (1, 2, 3, 4, 5)
DEC_OUTPUTS = (1, 2, 3, 4, 5, 7, 9)
INT_FACTORS = (1, 2, 3, 4, 5, 7)
INT_PHASES = (1, 2, 3, 4, 5, 8, 9)
INT_SIZES = (1, 2, 3, 5, 8)
BIQ_STAGES = (1, 2, 3)
BIQ_SHIFTS = (0, 1, 3)
BIQ_SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 33)
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))


def wrap(value, bits):
    return (value + 2**(bits - 1)) % 2**bits - 2**(bits - 1)


def narrow(acc, shift):
    return wrap(wrap(acc, 64) >> shift, 32)


def pools():
    rng = random.Random(31)
    x, c = [], []
    for mode in ('full', 'boundary'):
        for pool, size in ((x, POOL), (c, CPOOL)):
            if mode == 'full':
                values = [rng.randint(INT_MIN, INT_MAX) for _ in range(size)]
                for i, e in enumerate(EDGES):
                    values[(i * 7 + len(pool)) % size] = e
            else:
                values = [rng.choice(BOUNDARY) for _ in range(size)]
            pool.extend(values)
    return x, c


def fir(c, x, taps, n):
    z = [0] * (taps - 1) + x[:2 * n]
    return [narrow(sum(c[i] * z[k + i] for i in range(taps)), 31) for k in range(2 * n)]


def decimate(c, x, taps, m, n):
    z = [0] * (taps - 1) + x[:2 * n]
    return [narrow(sum(c[i] * z[k * m + i] for i in range(taps)), 31) for k in range(2 * n // m)]


def interpolate(c, x, factor, phases, n):
    z = [0] * (phases - 1) + x[:2 * n]
    return [narrow(sum(z[k + t] * c[factor - 1 - j + t * factor] for t in range(phases)), 31)
            for k in range(2 * n) for j in range(factor)]


def biquad(c, x, stages, post_shift, n):
    signal = x[:2 * n]
    for s in range(stages):
        b0, b1, b2, a1, a2 = c[5 * s:5 * s + 5]
        x1 = x2 = y1 = y2 = 0
        out = []
        for v in signal:
            y = narrow(b0 * v + b1 * x1 + b2 * x2 + a1 * y1 + a2 * y2, 31 - post_shift)
            out.append(y)
            x2, x1, y2, y1 = x1, v, y1, y
        signal = out
    return signal


def cases(x, c):
    """Rows of (kernel, a, b, n, x offset, c offset, expected) for both input pools."""
    rows = []
    for base in (0, 1):
        xb, cb = base * POOL, base * CPOOL
        k = 0

        def offsets():
            nonlocal k
            k += 1
            return xb + (k * 7) % 41, cb + (k * 3) % 13

        for taps in FIR_TAPS:
            for n in FIR_SIZES:
                xo, co = offsets()
                rows.append((0, taps, 0, n, xo, co, fir(c[co:], x[xo:], taps, n)))
        for taps in DEC_TAPS:
            for m in DEC_FACTORS:
                for o in DEC_OUTPUTS:
                    xo, co = offsets()
                    rows.append((1, taps, m, o * m, xo, co, decimate(c[co:], x[xo:], taps, m, o * m)))
        for factor in INT_FACTORS:
            for phases in INT_PHASES:
                for n in INT_SIZES:
                    xo, co = offsets()
                    rows.append((2, factor * phases, factor, n, xo, co,
                                 interpolate(c[co:], x[xo:], factor, phases, n)))
        for stages in BIQ_STAGES:
            for shift in BIQ_SHIFTS:
                for n in BIQ_SIZES:
                    xo, co = offsets()
                    rows.append((3, stages, shift, n, xo, co, biquad(c[co:], x[xo:], stages, shift, n)))
    return rows


def header(x, c, rows):
    def q31(values, name):
        body = ',\n'.join('    ' + ', '.join(f'(q31_t)0x{v & 0xFFFFFFFF:08X}' for v in values[i:i + 6])
                          for i in range(0, len(values), 6))
        return f'static const q31_t {name}[{len(values)}] = {{\n{body}\n}};\n'

    expected, table = [], []
    for kernel, a, b, n, xo, co, out in rows:
        table.append(f'    {{{kernel}, {a}, {b}, {n}, {xo}, {co}, {len(expected)}, {len(out)}}},')
        expected.extend(out)
    return (q31(x, 'Q31F_X') + q31(c, 'Q31F_C') + q31(expected, 'Q31F_EXPECTED')
            + f'static const q31f_case_t Q31F_CASES[{len(rows)}] = {{\n' + '\n'.join(table) + '\n};\n')


# The upstream Helium biquad computes its loop count as (blockSize - 2) >> 2, which wraps for blockSize < 2: the
# call then runs for about 2^30 iterations past its buffers and the image never finishes. The negative control
# leaves those cases out when it replaces the biquad; the upstream biquad still fails its blockSize >= 2 cases.
CONTROL_MIN_BIQ_SIZE = 2


def control_rows(rows, replaced):
    """The rows a negative control runs, given the file names of the replaced kernels."""
    if Path(KERNELS[3]).name not in replaced:
        return rows
    return [r for r in rows if r[0] != 3 or r[3] >= CONTROL_MIN_BIQ_SIZE]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True, help='CMSIS/Core directory')
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'Testing/cmake/target/corstone300_tests.ld',
                        help='Linker script (default: the Corstone-300 layout of Testing/cmake/target)')
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument('--fvp-root', type=Path, help='Corstone-300 model package root')
    model.add_argument('--fvp', type=Path, help='FVP_Corstone_SSE-300_Ethos-U55 executable (instead of --fvp-root)')
    parser.add_argument('--compiler', default='arm-none-eabi-gcc',
                        help='arm-none-eabi-gcc, or an ATfE clang (compiles with --target=arm-none-eabihf)')
    parser.add_argument('--linker', default='arm-none-eabi-gcc', help='Arm GNU driver used to link')
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='Upstream kernel replacing the checkout file of the same name (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    x_pool, c_pool = pools()
    rows = cases(x_pool, c_pool)
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(s).name for s in KERNELS}
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    if replacements:
        rows = control_rows(rows, replacements)
    sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in KERNELS]
    sources += [repo / 'Source' / s for s in INITS]
    sources += [here / 'mve_q31_filter_exact.c', here / 'corstone300_console.c']
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    # The replaced kernels' faulty paths are the Helium ones, so a negative control builds only that image.
    builds = BUILDS[:1] if args.source else BUILDS
    failed = False
    for image, cpu in builds:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'q31_filter_cases.h').write_text(header(x_pool, c_pool, rows))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DQ31F_IMAGE="{image}"']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in [build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                        device / 'Include']:
            cflags += ['-I' + str(include.resolve())]
        objects = []
        for source in sources:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_q31_filter_exact.elf'
        subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *objects,
                        str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                        '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                        '-I' + str(device / 'Include'),
                        '-L' + str(args.platform_linker.resolve().parent), '-T' + str(args.platform_linker.resolve()),
                        '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
        cmd = [str(model_exe), '-a', str(elf)]
        for setting in ['mps3_board.visualisation.disable-visualisation=1',
                        'mps3_board.uart0.out_file=-', 'mps3_board.uart0.unbuffered_output=1',
                        'mps3_board.uart0.shutdown_on_eot=1', 'mps3_board.uart0.shutdown_tag=EXITTHESIM']:
            cmd += ['-C', setting]
        for port in [0, 1, 2, 5]:
            cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        expected = f'PASS: {len(rows)} Q31 filter exactness cases ({image})'
        # The UART shutdown path returns zero even when the test reports failure.
        if args.source:
            # Every replaced kernel must report its own failure; a FAIL line from another kernel is not enough.
            replaced = sorted(Path(name).stem for name in replacements)
            undetected = [k for k in replaced
                          if not any(re.fullmatch(rf'FAIL: {k} \d+ of \d+ cases', line.strip())
                                     for line in log.splitlines())]
            if undetected or 'PASS:' in log:
                print(f'negative control did not fail as expected; no failure reported for {undetected or "-"}')
                raise SystemExit(1)
            print(f'negative control failed as expected for {", ".join(replaced)}')
        elif result.returncode or 'FAIL:' in log or expected not in log:
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
