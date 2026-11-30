#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the MVE Q31 product-truncation regression (arm_dot_prod_q31, arm_power_q31) on Corstone-300 (M55).

Expected results are computed here in Python integers: the sum over the block of (a * b) >> 14, wrapped to
64 bits. The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU
toolchain. For the negative control, pass an unmodified upstream copy of arm_dot_prod_q31.c or
arm_power_q31.c through --source; it replaces the checkout's file of the same name and must make the run fail.
"""
import argparse
import os
import random
import subprocess
from pathlib import Path

KERNELS = ['BasicMathFunctions/arm_dot_prod_q31.c', 'StatisticsFunctions/arm_power_q31.c']
SIZES = tuple(range(0, 21)) + (31, 32, 33, 255, 256, 1023, 1024)
COUNT = max(SIZES)
INT_MIN, INT_MAX = -2**31, 2**31 - 1
EXPECTED = f'PASS: {2 * len(SIZES)} MVE Q31 product-truncation cases'


def wrap64(value):
    return (value + 2**63) % 2**64 - 2**63


def inputs():
    edges = [INT_MIN, INT_MAX, INT_MIN + 1, INT_MAX - 1, -0x4001, -0x4000, -0x3FFF, -1, 0, 1, 0x3FFF, 0x4000,
             0x4001, 100000, -100000]
    rng = random.Random(7)
    a = (edges + [rng.randint(INT_MIN, INT_MAX) for _ in range(COUNT)])[:COUNT]
    b = (list(reversed(edges)) + [rng.randint(INT_MIN, INT_MAX) for _ in range(COUNT)])[:COUNT]
    # Four equal squares whose low bits the old Helium rounding changed: the first full vector.
    a[:4] = [100000] * 4
    return a, b


def prefix_sums(products):
    sums = []
    for n in SIZES:
        sums.append(wrap64(sum(p >> 14 for p in products[:n])))
    return sums


def header(a, b):
    def q31(values, name):
        body = ',\n'.join(f'    (q31_t)0x{v & 0xFFFFFFFF:08X}' for v in values)
        return f'static const q31_t {name}[{len(values)}] = {{\n{body}\n}};\n'

    def q63(values, name):
        body = ',\n'.join(f'    (q63_t)0x{v & 0xFFFFFFFFFFFFFFFF:016X}ULL' for v in values)
        return f'static const q63_t {name}[{len(values)}] = {{\n{body}\n}};\n'

    dot = prefix_sums([x * y for x, y in zip(a, b)])
    power = prefix_sums([x * x for x in a])
    return (f'static const uint32_t Q31_TRUNC_SIZES[] = {{{", ".join(map(str, SIZES))}}};\n'
            + q31(a, 'Q31_TRUNC_A') + q31(b, 'Q31_TRUNC_B') + q63(dot, 'Q31_TRUNC_DOT')
            + q63(power, 'Q31_TRUNC_POWER'))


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
(build / 'q31_trunc_cases.h').write_text(header(*inputs()))
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
replacements = {s.name: s.resolve() for s in args.source}
unknown = set(replacements) - {Path(s).name for s in KERNELS}
if unknown:
    parser.error(f'--source names not among the kernels: {sorted(unknown)}')
sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in KERNELS]
sources += [here / 'mve_q31_product_truncation.c', here / 'corstone300_console.c']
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
elf = build / 'mve_q31_product_truncation.elf'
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
result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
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
