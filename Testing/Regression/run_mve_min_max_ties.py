#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the MVE min/max tie and saturation regression (Q7, Q15, Q31) on Corstone-300 (M55).

arm_min, arm_max, arm_absmin and arm_absmax must return the value and the index of its first occurrence, as
the scalar paths do, with |INT_MIN| saturated to INT_MAX. The cases and their expected results are computed
here: blocks drawn from small value sets (so every block has ties), blocks of one repeated value and blocks of
only the type's minimum and maximum. The regression compiles with the given compiler (Arm GNU or ATfE clang)
and links with an Arm GNU toolchain. For the negative control, pass unmodified upstream copies of one or more
of the twelve kernels through --source; each replaces the checkout's file of the same name, and the run
must then report a failure.
"""
import argparse
import os
from pathlib import Path
import random
import subprocess

TYPES = {'q7': 8, 'q15': 16, 'q31': 32}
OPS = ('min', 'max', 'absmin', 'absmax')
KERNELS = [f'StatisticsFunctions/arm_{op}_{t}.c' for t in TYPES for op in OPS]
SHORT = list(range(1, 41)) + [63, 64, 65, 127, 128, 129, 255, 256, 257]
LONG = [511, 512, 513, 767, 768, 769]


def blocks(bits, rng):
    lo, hi = -2**(bits - 1), 2**(bits - 1) - 1
    small = [lo, lo + 1, -1, 0, 1, hi - 1, hi]
    out = []
    for n in SHORT + (LONG if bits == 8 else []):
        for v in (lo, 0, hi):
            out.append([v] * n)
        for _ in range(3):
            out.append([rng.choice(small) for _ in range(n)])
        out.append([rng.choice((lo, hi)) for _ in range(n)])
    return out, lo, hi


def expected(values, op, lo, hi):
    mag = [hi if v == lo else abs(v) for v in values]
    data = {'min': values, 'max': values, 'absmin': mag, 'absmax': mag}[op]
    best = (min if op in ('min', 'absmin') else max)(data)
    return best, data.index(best)


def header():
    rng = random.Random(7)
    text = ''
    total = 0
    for t, bits in TYPES.items():
        cases, lo, hi = blocks(bits, rng)
        pool = [v for c in cases for v in c]
        ctype = f'q{bits - 1}_t'
        width = bits // 4
        mask = 2**bits - 1
        body = ',\n'.join(f'    ({ctype})0x{v & mask:0{width}X}' for v in pool)
        text += f'static const {ctype} TIES_POOL_{t}[{len(pool)}] = {{\n{body}\n}};\n'
        rows, offset = [], 0
        for c in cases:
            results = [expected(c, op, lo, hi) for op in OPS]
            vals = ', '.join(f'({ctype})0x{v & mask:0{width}X}' for v, _ in results)
            idxs = ', '.join(str(i) for _, i in results)
            rows.append(f'    {{{offset}u, {len(c)}u, {{{vals}}}, {{{idxs}}}}}')
            offset += len(c)
        text += (f'typedef struct {{ uint32_t offset; uint32_t length; {ctype} value[4]; uint32_t index[4]; }} '
                 f'ties_case_{t};\n'
                 f'static const ties_case_{t} TIES_CASES_{t}[{len(cases)}] = {{\n' + ',\n'.join(rows) + '\n};\n')
        total += 4 * len(cases)
    return text, total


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
build = args.build_dir.resolve()
build.mkdir(parents=True, exist_ok=True)
text, total = header()
(build / 'min_max_ties_cases.h').write_text(text)
EXPECTED = f'PASS: {total} MVE min/max tie cases'
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
replacements = {s.name: s.resolve() for s in args.source}
unknown = set(replacements) - {Path(s).name for s in KERNELS}
if unknown:
    parser.error(f'--source names not among the twelve kernels: {sorted(unknown)}')
sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in KERNELS]
sources += [here / 'mve_min_max_ties.c', here / 'corstone300_console.c']
is_clang = 'clang' in Path(args.compiler).name
cflags = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
          '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
if is_clang:
    cflags = ['--target=arm-none-eabihf'] + cflags
for include in [build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include']:
    cflags += ['-I' + str(include.resolve())]
objects = []
for source in sources:
    obj = build / (source.stem + '.o')
    subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
    objects.append(str(obj))
elf = build / 'mve_min_max_ties.elf'
link = [args.linker, '-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', *objects,
        str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
        '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
        '-I' + str(device / 'Include'),
        '-L' + str(args.platform_linker.resolve().parent), '-T' + str(args.platform_linker.resolve()),
        '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)]
subprocess.run(link, check=True)
env = os.environ.copy()
if args.fvp_root:
    fvp = args.fvp_root.resolve()
    env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
        ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
    model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
else:
    model_exe = args.fvp.resolve()
cmd = [str(model_exe), '-a', str(elf)]
for setting in ['mps3_board.visualisation.disable-visualisation=1',
                'mps3_board.uart0.out_file=-', 'mps3_board.uart0.unbuffered_output=1',
                'mps3_board.uart0.shutdown_on_eot=1', 'mps3_board.uart0.shutdown_tag=EXITTHESIM']:
    cmd += ['-C', setting]
for port in [0, 1, 2, 5]:
    cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
log = result.stdout + result.stderr
(build / 'run.log').write_text(log)
print(log)
# The UART shutdown path returns zero even when the test reports failure.
if args.source:
    if 'FAIL:' not in log or EXPECTED in log:
        print('negative control did not fail as expected')
        raise SystemExit(1)
    print('negative control failed as expected')
elif result.returncode or 'FAIL:' in log or EXPECTED not in log:
    raise SystemExit(1)
