#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Q15 and Q7 FIR exactness regression (arm_fir_q15, arm_fir_q7) on Corstone-300 (M55).

Expected outputs are the plain C paths' arithmetic in Python integers: the products of the numTaps coefficients
and samples are added exactly, the sum is shifted right by 15 (Q15) or 7 (Q7) and saturated to the output type.
Every case makes two calls of blockSize samples on one instance, with a zero-length call between them, so the
state carried between calls is checked as well. The image runs every case three times: in the middle of readable
memory, with the state, input, coefficients and output each ending at an inaccessible MPU region, and with each
starting right after one (see mve_fir_q15_q7_exact.c). The regression compiles with the given compiler (Arm GNU or
ATfE clang) and links with an Arm GNU toolchain. Three images are built and run: Helium (-mcpu=cortex-m55), plain
C (-mcpu=cortex-m55+nomve) and the unrolled DSP-extension path (-mcpu=cortex-m55+nomve with
ARM_MATH_LOOPUNROLL); each must pass, which checks this model against the scalar paths too. For the negative
control, pass unmodified upstream copies of the kernels through --source; each replaces the checkout's file of
the same name and must make the run fail.
"""
import argparse
import os
import random
import re
import subprocess
from pathlib import Path

FI = 'FilteringFunctions/'
# name, bits, coefficients per Helium vector, largest numTaps, bound of the fine coefficients
KERNELS = (('arm_fir_q15', 16, 8, 82, 4096), ('arm_fir_q7', 8, 16, 146, 16))
SOURCES = [FI + f'{k[0]}.c' for k in KERNELS]
INITS = [FI + 'arm_fir_init_q15.c', FI + 'arm_fir_init_q7.c']
SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 34, 35)
# Tap counts of the full and boundary modes: both ends of every specialised Helium path and of the general
# paths' vector counts (the fine mode runs every tap count).
EXTRA_TAPS = ((1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33, 34, 39, 40, 41, 47, 48, 49, 64, 65, 80, 82),
              (1, 2, 3, 5, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 66, 79, 80, 81, 95, 96, 97, 112, 113,
               128, 129, 144, 145, 146))
# fine: full-range samples and small coefficients, so few outputs saturate and a wrong sample shows;
# full: full-range samples and coefficients; boundary: values whose sums sit at the saturation limits.
MODES = ('fine', 'full', 'boundary')
XPOOL, CPOOL = 160, 176
X_OFFSETS, C_OFFSETS = 41, 13
# name, -mcpu, extra definitions
BUILDS = (('helium', 'cortex-m55', []),
          ('scalar', 'cortex-m55+nomve', []),
          ('unrolled', 'cortex-m55+nomve', ['-DARM_MATH_LOOPUNROLL']))


def saturate(value, bits):
    return max(-2**(bits - 1), min(2**(bits - 1) - 1, value))


def edges(bits):
    top = 2**(bits - 1)
    return [-top, top - 1, -top + 1, top - 2, -1, 0, 1, top // 2, -top // 2, top // 4 - 1, -top // 4]


def boundary(bits):
    top = 2**(bits - 1)
    return [1, -1, 2, -2, 3, top - 1, -top, top // 2, -top // 2, top - 2, -top + 1, top // 4, top // 8, 0,
            top // 2 - 1, -top // 2 - 1]


def pools(kernel):
    """(x pools, c pools) of one kernel: x for the full-range and boundary samples, c for each mode."""
    _, bits, _, _, fine = KERNELS[kernel]
    rng = random.Random(1507 + bits)
    low, high = -2**(bits - 1), 2**(bits - 1) - 1

    def full(size):
        values = [rng.randint(low, high) for _ in range(size)]
        for i, e in enumerate(edges(bits)):
            values[(i * 13 + 5) % size] = e
        return values

    def chosen(size):
        return [rng.choice(boundary(bits)) for _ in range(size)]

    x = [full(XPOOL), chosen(XPOOL)]
    c = [[rng.randint(-fine, fine) for _ in range(CPOOL)], full(CPOOL), chosen(CPOOL)]
    return x, c


def coefficients(kernel, c, taps):
    """The numTaps coefficients of a case. arm_fir_q15 documents an even numTaps: its plain C path leaves out
    the last coefficient of an odd count, so an odd Q15 case has a zero there."""
    values = list(c[:taps])
    if kernel == 0 and taps % 2:
        values[-1] = 0
    return values


def fir(kernel, c, x, taps, n):
    """Outputs of two calls of n samples on a cleared instance."""
    bits = KERNELS[kernel][1]
    c = coefficients(kernel, c, taps)
    z = [0] * (taps - 1) + list(x[:2 * n])
    return [saturate(sum(c[i] * z[k + i] for i in range(taps)) >> (bits - 1), bits) for k in range(2 * n)]


def cases(all_pools):
    """Rows of (kernel, mode, taps, n, x offset, c offset, expected)."""
    rows = []
    for kernel, (_, _, _, max_taps, _) in enumerate(KERNELS):
        x, c = all_pools[kernel]
        k = 0
        for mode in range(len(MODES)):
            for taps in (range(1, max_taps + 1) if mode == 0 else EXTRA_TAPS[kernel]):
                for n in SIZES:
                    k += 1
                    xo, co = (k * 7) % X_OFFSETS, (k * 3) % C_OFFSETS
                    rows.append((kernel, mode, taps, n, xo, co,
                                 fir(kernel, c[mode][co:], x[mode == 2][xo:], taps, n)))
    return rows


def header(all_pools, rows):
    def array(values, ctype, bits, per_line=8):
        mask, width = 2**bits - 1, bits // 4
        return ',\n'.join('    ' + ', '.join(f'({ctype})0x{v & mask:0{width}X}' for v in values[i:i + per_line])
                          for i in range(0, len(values), per_line))

    text = ''
    for kernel, (_, bits, _, _, _) in enumerate(KERNELS):
        ctype, tag = f'q{bits - 1}_t', f'Q{bits - 1}'
        x, c = all_pools[kernel]
        for name, group in (('X', x), ('C', c)):
            body = ',\n'.join('  {\n' + array(pool, ctype, bits) + '\n  }' for pool in group)
            text += f'static const {ctype} FIRQ_{tag}_{name}[{len(group)}][{len(group[0])}] = {{\n{body}\n}};\n'
        expected = [v for r in rows if r[0] == kernel for v in r[6]]
        text += (f'static const {ctype} FIRQ_{tag}_EXPECTED[{len(expected)}] = {{\n'
                 + array(expected, ctype, bits) + '\n};\n')
    table = '\n'.join(f'    {{{kernel}, {mode}, {taps}, {n}, {xo}, {co}}},'
                      for kernel, mode, taps, n, xo, co, _ in rows)
    return text + f'static const firq_case_t FIRQ_CASES[{len(rows)}] = {{\n{table}\n}};\n'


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
    all_pools = [pools(kernel) for kernel in range(len(KERNELS))]
    rows = cases(all_pools)
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(s).name for s in SOURCES}
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in SOURCES]
    sources += [repo / 'Source' / s for s in INITS]
    sources += [here / 'mve_fir_q15_q7_exact.c', here / 'corstone300_console.c']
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
    for image, cpu, defines in builds:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'fir_q15_q7_cases.h').write_text(header(all_pools, rows))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DFIRQ_IMAGE="{image}"', *defines]
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in [build, here, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                        device / 'Include']:
            cflags += ['-I' + str(include.resolve())]
        objects = []
        for source in sources:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_fir_q15_q7_exact.elf'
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
        expected = f'PASS: {len(rows)} FIR q15/q7 exactness cases ({image})'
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
