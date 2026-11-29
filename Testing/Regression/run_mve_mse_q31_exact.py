#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the MVE arm_mse_q31 bit-exactness regression on Corstone-300 (M55).

Expected results come from the scalar formula in Python integers: d = sat32((a >> 1) - (b >> 1)),
sum of (d * d) >> 14 over the block, then (sum // n) >> 15 wrapped to 32 bits as the (q31_t) cast wraps. The
regression compiles with the given compiler (Arm GNU or an LLVM clang) and links with an Arm GNU toolchain. For
the negative control, pass an unmodified upstream copy of arm_mse_q31.c through --source; it replaces the
checkout's file and must make the run fail.
"""
import argparse
import os
import random
import subprocess
from pathlib import Path

KERNEL = 'StatisticsFunctions/arm_mse_q31.c'
INT_MIN, INT_MAX = -2**31, 2**31 - 1


def sat32(value):
    return max(INT_MIN, min(INT_MAX, value))


def wrap32(value):
    return (value + 2**31) % 2**32 - 2**31


def scalar_mse(a, b):
    total = 0
    for x, y in zip(a, b):
        d = sat32((x >> 1) - (y >> 1))
        total += (d * d) >> 14
    assert 0 <= total < 2**63
    return wrap32((total // len(a)) >> 15)


def boundary_roots():
    # d with d * d = -7 (mod 2^29): each (d * d) >> 14 drops 2^14 - 7, so the scalar mean lands one below a
    # multiple of 2^15, while a sum rounded at bit 8 lands on it.
    target, roots = 2**29 - 7, {x for x in range(8) if (x * x + 7) % 8 == 0}
    for k in range(4, 30):
        roots = {y for x in roots for y in (x, x + 2**(k - 1)) if (y * y - target) % 2**k == 0}
    return sorted(roots)


def cases():
    rng = random.Random(84)
    roots = boundary_roots()

    def rand(n):
        return [rng.randint(INT_MIN, INT_MAX) for _ in range(n)]

    out = []
    for n in list(range(1, 10)) + [16, 17, 255]:
        out.append((f'random_n{n}', rand(n), rand(n)))
        d = [roots[n % len(roots)] * (1 if i % 2 else -1) for i in range(n)]
        c = [rng.randint(-2**29, 2**29 - 1) for _ in range(n)]
        out.append((f'boundary_n{n}', [2 * (x + y) for x, y in zip(d, c)], [2 * y for y in c]))
    for n in (1, 4, 5, 7):
        out.append((f'min_vs_max_n{n}', [INT_MIN] * n, [INT_MAX] * n))
        out.append((f'max_vs_min_n{n}', [INT_MAX] * n, [INT_MIN] * n))
    for n in (3, 8, 9):
        a = [INT_MIN if i % 2 else INT_MAX for i in range(n)]
        out.append((f'mixed_signs_n{n}', a, [-x if x != INT_MIN else INT_MAX for x in a]))
        out.append((f'extreme_vs_random_n{n}', a, rand(n)))
    out.append(('min_vs_min_n6', [INT_MIN] * 6, [INT_MIN] * 6))
    out.append(('max_vs_zero_n5', [INT_MAX] * 5, [0] * 5))
    out.append(('min_vs_zero_n5', [INT_MIN] * 5, [0] * 5))
    edges = [INT_MIN, INT_MAX, INT_MIN + 1, INT_MAX - 1, -0x8002, -0x8000, -0x7FFE, -2, -1, 0, 1, 2, 0x7FFE,
             0x8000, 0x8002, 200000, -200000]
    out.append(('edges_n17', edges, list(reversed(edges))))
    for n in (6, 11, 33, 64, 100, 255):
        a = [rng.randint(-2**16, 2**16) for _ in range(n)]
        out.append((f'small_random_n{n}', a, [rng.randint(-2**16, 2**16) for _ in range(n)]))
    for n in (13, 128, 255):
        out.append((f'random_b_n{n}', rand(n), rand(n)))
    return out


def header(all_cases):
    a, b, rows, offset = [], [], [], 0
    for name, x, y in all_cases:
        rows.append(f'    {{"{name}", {offset}U, {len(x)}U, (q31_t)0x{scalar_mse(x, y) & 0xFFFFFFFF:08X}}}')
        a += x
        b += y
        offset += len(x)

    def q31(values, name):
        body = ',\n'.join(f'    (q31_t)0x{v & 0xFFFFFFFF:08X}' for v in values)
        return f'static const q31_t {name}[{len(values)}] = {{\n{body}\n}};\n'

    return ('typedef struct {\n    const char *name;\n    uint32_t offset;\n    uint32_t n;\n    q31_t expected;\n'
            '} mse_q31_case_t;\n' + q31(a, 'MSE_Q31_A') + q31(b, 'MSE_Q31_B')
            + 'static const mse_q31_case_t MSE_Q31_CASES[] = {\n' + ',\n'.join(rows) + '\n};\n')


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
                    help='arm-none-eabi-gcc, or a clang (compiles with --target=arm-none-eabihf)')
parser.add_argument('--linker', default='arm-none-eabi-gcc', help='Arm GNU driver used to link')
parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
parser.add_argument('--build-dir', type=Path, required=True)
parser.add_argument('--source', type=Path, help='Upstream arm_mse_q31.c replacing the checkout file (negative control)')
args = parser.parse_args()
if args.source is not None and args.source.name != Path(KERNEL).name:
    parser.error(f'--source must be a copy of {Path(KERNEL).name}')
repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
build = args.build_dir.resolve()
build.mkdir(parents=True, exist_ok=True)
all_cases = cases()
expected = f'PASS: {len(all_cases)} arm_mse_q31 cases bit-exact'
(build / 'mse_q31_cases.h').write_text(header(all_cases))
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
sources = [args.source.resolve() if args.source else repo / 'Source' / KERNEL,
           here / 'mve_mse_q31_exact.c', here / 'corstone300_console.c']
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
elf = build / 'mve_mse_q31_exact.elf'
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
    if 'FAIL:' not in log or expected in log:
        print('negative control did not fail as expected')
        raise SystemExit(1)
    print('negative control failed as expected')
elif result.returncode or 'FAIL:' in log or expected not in log:
    raise SystemExit(1)
