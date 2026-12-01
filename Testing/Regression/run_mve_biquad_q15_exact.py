#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Q15 biquad exactness regression (arm_biquad_cascade_df1_q15) on Corstone-300 (M55).

Expected outputs and final states are the plain C path's arithmetic in Python integers: the five 2.30 products
are added exactly, the sum is shifted right by 15 - postShift, truncating, and saturated to 16 bits. Every case
makes a call, a zero-length call and a second call on one instance, with every buffer first ending at an
MPU-inaccessible guard and then starting after one (mve_biquad_q15_exact.c). The regression compiles with the
given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. Three images are built and run, and
each must pass: Helium (-mcpu=cortex-m55, the ARM_MATH_MVEI path), DSP extension (-mcpu=cortex-m55+nomve, the
ARM_MATH_DSP path) and plain C (-mcpu=cortex-m55+nomve+nodsp, neither macro); the image refuses to compile when
its flags select another path. For the negative control, pass the unmodified upstream kernel through --source;
it replaces the checkout's file and must make the run fail. The control leaves out the blockSize < 4 cases
and the zero-length calls, where the upstream Helium kernel never returns (see control_rows).
"""
import argparse
import os
import random
import re
import subprocess
from pathlib import Path

KERNEL = 'FilteringFunctions/arm_biquad_cascade_df1_q15.c'
INIT = 'FilteringFunctions/arm_biquad_cascade_df1_init_q15.c'
INT_MIN, INT_MAX = -2**15, 2**15 - 1
POOL, CGROUPS = 112, 8
# 0x4000 times 1 is half an output LSB at postShift 0: a narrowing that rounds gives 1 where the plain C gives 0.
EDGES = [INT_MIN, INT_MAX, INT_MIN + 1, INT_MAX - 1, -1, 0, 1, 2, -2, 0x4000, -0x4000, 0x3FFF, 0x7F, -0x80]
MODES = ('full', 'small', 'edge')
STAGES = (1, 2, 3)
# Up to postShift 13 the shifted sum of five products fits 32 bits. The plain C and DSP-extension paths keep
# only its low 32 bits before saturating, so beyond 13 they can wrap where the Helium path saturates.
SHIFTS = (0, 1, 3, 13)
# The Helium kernel takes whole vectors from blockSize 10 and makes four outputs per vector.
SIZES = tuple(range(18)) + (33,)
# (image name, -mcpu, BQ15_EXPECTED_PATH, path name printed by the image)
BUILDS = (('helium', 'cortex-m55', 0, 'helium'),
          ('dsp', 'cortex-m55+nomve', 1, 'dsp'),
          ('plain_c', 'cortex-m55+nomve+nodsp', 2, 'plain C'))


def wrap(value, bits):
    return (value + 2**(bits - 1)) % 2**bits - 2**(bits - 1)


def ssat16(value):
    return max(INT_MIN, min(INT_MAX, value))


def biquad(c, x, stages, post_shift, state, narrow_bits=32):
    """The plain C path over x from the given state: (outputs, final state). The coefficients are
    {b0, 0, b1, b2, a1, a2} per stage and the state {x[n-1], x[n-2], y[n-1], y[n-2]}. narrow_bits is the width
    the shifted sum is cut to before the saturation (__SSAT takes an int32_t)."""
    signal, final = list(x), []
    for s in range(stages):
        b0, _, b1, b2, a1, a2 = c[6 * s:6 * s + 6]
        x1, x2, y1, y2 = state[4 * s:4 * s + 4]
        out = []
        for v in signal:
            acc = b0 * v + b1 * x1 + b2 * x2 + a1 * y1 + a2 * y2
            y = ssat16(wrap(acc >> (15 - post_shift), narrow_bits))
            out.append(y)
            x2, x1, y2, y1 = x1, v, y1, y
        final += [x1, x2, y1, y2]
        signal = out
    return signal, final


def pools():
    """Inputs and coefficients for each mode: full range, small coefficients (few saturations), edge values."""
    rng = random.Random(15)
    x, c = [], []
    for mode in MODES:
        if mode == 'edge':
            xs = [rng.choice(EDGES) for _ in range(POOL)]
            cs = [rng.choice(EDGES) for _ in range(6 * CGROUPS)]
        else:
            bound = (INT_MIN, INT_MAX) if mode == 'full' else (-4096, 4095)
            xs = [rng.randint(INT_MIN, INT_MAX) for _ in range(POOL)]
            cs = [rng.randint(*bound) for _ in range(6 * CGROUPS)]
            for i, e in enumerate(EDGES):
                xs[(i * 7) % POOL] = e
            if mode == 'full':
                for i, e in enumerate(EDGES):
                    cs[(i * 5) % (6 * CGROUPS)] = e
        for group in range(CGROUPS):
            cs[6 * group + 1] = 0
        x.extend(xs)
        c.extend(cs)
    return x, c


def cases(x, c):
    """Rows of (stages, postShift, n, seeded, zero-length call, x offset, c offset, state offset,
    outputs + final state)."""
    rows = []
    for base in range(len(MODES)):
        xb, cb = base * POOL, base * 6 * CGROUPS
        k = 0
        for stages in STAGES:
            for shift in SHIFTS:
                for n in SIZES:
                    k += 1
                    xo, co, so = xb + (k * 7) % 41, cb + 6 * ((k * 5) % (CGROUPS - 2)), xb + (k * 5) % 89
                    # A zero-length case starts from a nonzero state, which the kernel must leave as it is.
                    seeded = int(n == 0 or k % 2 == 0)
                    state = x[so:so + 4 * stages] if seeded else [0] * (4 * stages)
                    out, final = biquad(c[co:], x[xo:xo + 2 * n], stages, shift, state)
                    rows.append((stages, shift, n, seeded, 1, xo, co, so, out + final))
    return rows


def header(x, c, rows):
    def q15(values, name):
        body = ',\n'.join('    ' + ', '.join(f'{v}' for v in values[i:i + 12]) for i in range(0, len(values), 12))
        return f'static const q15_t {name}[{len(values)}] = {{\n{body}\n}};\n'

    expected, table = [], []
    for stages, shift, n, seeded, zero, xo, co, so, values in rows:
        table.append(f'    {{{stages}, {shift}, {n}, {seeded}, {zero}, {xo}, {co}, {so}, {len(expected)}}},')
        expected.extend(values)
    return (q15(x, 'Q15B_X') + q15(c, 'Q15B_C') + q15(expected, 'Q15B_EXPECTED')
            + f'static const bq15_case_t Q15B_CASES[{len(rows)}] = {{\n' + '\n'.join(table) + '\n};\n')


# The upstream Helium kernel computes its loop count as (blockSize - 4) >> 2, which wraps for blockSize < 4
# (blockSize 0 included): the call then runs for about 2^30 iterations past its buffers and the image never
# finishes. The negative control leaves those cases and every case's zero-length call out; the upstream kernel
# still fails every blockSize >= 4.
CONTROL_MIN_SIZE = 4
# What the upstream Helium kernel must report: its first vector load starts two samples before the input.
CONTROL_LINE = r'FAIL: arm_biquad_cascade_df1_q15 .* accessed memory before the start of the input'


def control_rows(rows):
    """The rows a negative control runs, without their zero-length calls."""
    return [r[:4] + (0,) + r[5:] for r in rows if r[2] >= CONTROL_MIN_SIZE]


def main(argv=None):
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
    parser.add_argument('--source', type=Path,
                        help='Upstream arm_biquad_cascade_df1_q15.c replacing the checkout file (negative control)')
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    x_pool, c_pool = pools()
    rows = cases(x_pool, c_pool)
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    kernel = repo / 'Source' / KERNEL
    if args.source:
        if args.source.name != kernel.name:
            parser.error(f'--source must be a {kernel.name}')
        if not args.source.is_file():
            parser.error(f'--source file not found: {args.source}')
        kernel = args.source.resolve()
        rows = control_rows(rows)
    sources = [kernel, repo / 'Source' / INIT, here / 'mve_biquad_q15_exact.c', here / 'corstone300_console.c']
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    # The upstream kernel's faulty path is the Helium one, so a negative control builds only that image.
    builds = BUILDS[:1] if args.source else BUILDS
    failed = False
    for image, cpu, path, path_name in builds:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'biquad_q15_cases.h').write_text(header(x_pool, c_pool, rows))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DBQ15_EXPECTED_PATH={path}']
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
        elf = build / 'mve_biquad_q15_exact.elf'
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
        lines = [line.strip() for line in log.splitlines()]
        # The UART shutdown path returns zero even when the test reports failure.
        if args.source:
            summary = rf'FAIL: arm_biquad_cascade_df1_q15 \d+ of {len(rows)} cases \({re.escape(path_name)}\)'
            missing = [p for p in (summary, CONTROL_LINE) if not any(re.fullmatch(p, line) for line in lines)]
            if missing or 'PASS:' in log:
                print(f'negative control did not fail as expected; missing {missing or "-"}')
                raise SystemExit(1)
            print('negative control failed as expected')
        elif (result.returncode or 'FAIL:' in log
              or f'PASS: {len(rows)} Q15 biquad exactness cases ({path_name})' not in lines):
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
