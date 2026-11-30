#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the MVE arm_cmplx_mag_q31 bit-exactness regression on Corstone-300 (M55).

Expected results come from the scalar formula in Python integers: s = ((re * re) >> 33) + ((im * im) >> 33), then
arm_sqrt_q31(s) step by step (normalisation, start value from sqrt_initial_lut_q31, three Newton-Raphson steps,
each product shifted and wrapped to 32 bits as the C casts wrap). The image also checks --random-blocks blocks of
255 pseudo-random elements against the same formula with the library's arm_sqrt_q31. The regression compiles with
the given compiler (Arm GNU or an LLVM clang) and links with an Arm GNU toolchain. For the negative control, pass
an unmodified upstream copy of arm_cmplx_mag_q31.c through --source; it replaces the checkout's file and must make
the run fail.
"""
import argparse
import math
import os
import random
import re
import subprocess
from pathlib import Path

KERNEL = 'ComplexMathFunctions/arm_cmplx_mag_q31.c'
INT_MIN, INT_MAX = -2**31, 2**31 - 1


def wrap32(value):
    return (value + 2**31) % 2**32 - 2**31


def read_lut(repo):
    text = (repo / 'Source/CommonTables/arm_common_tables.c').read_text()
    body = re.search(r'sqrt_initial_lut_q31\[32\][^{]*\{([^}]*)\}', text).group(1)
    lut = [int(v) for v in re.findall(r'-?\d+', body)]
    assert len(lut) == 32
    return lut


def sqrt_q31(x, lut):
    if x <= 0:
        return 0
    sign_bits = 31 - x.bit_length()
    number = wrap32(x << (sign_bits - (sign_bits & 1)))
    var1 = lut[(number >> 26) - 8]
    for _ in range(3):
        temp = wrap32((var1 * var1) >> 28)
        temp = wrap32((number * temp) >> 31)
        temp = wrap32(0x30000000 - temp)
        var1 = wrap32((var1 * temp) >> 29)
    var1 = wrap32((number * var1) >> 28)
    return var1 >> (sign_bits // 2)


def square_sum(re_, im):
    return ((re_ * re_) >> 33) + ((im * im) >> 33)


def component(t):
    # Smallest r >= 0 with (r * r) >> 33 == t, for 0 <= t <= 2^29: consecutive squares >> 33 differ by at most 1
    # below 2^32, so every t is reached. 2^31 is stored as INT32_MIN.
    if t == 0:
        return 0
    r = 1 + math.isqrt(t * 2**33 - 1)
    assert (r * r) >> 33 == t
    return INT_MIN if r == 2**31 else r


def pair_for(s, rng):
    # (re, im) whose scalar square sum is s, 0 <= s <= 2^30, with random signs and a random split.
    low = max(0, s - 2**29)
    a = rng.randint(low, min(s, 2**29))
    pair = [component(a), component(s - a)]
    pair = [v if v == INT_MIN or rng.random() < 0.5 else -v for v in pair]
    assert square_sum(*pair) == s
    return pair if rng.random() < 0.5 else pair[::-1]


def sqrt_targets():
    out = {0, 2**30, 2**30 - 1}
    for k in range(31):
        out |= {2**k - 1, 2**k, 2**k + 1}
    # Each boundary of the start-value table, at every even normalisation shift.
    for j in range(8, 33):
        for shift in range(0, 31, 2):
            v = (j << 26) >> shift
            out |= {v - 1, v, v + 1}
    out |= set(range(1024))
    return sorted(v for v in out if 0 <= v <= 2**30)


def cases():
    rng = random.Random(100)

    def rand(n, lo=INT_MIN, hi=INT_MAX):
        return [rng.randint(lo, hi) for _ in range(2 * n)]

    out = []
    targets = sqrt_targets()
    out.append(('sqrt_targets', [v for s in targets for v in pair_for(s, rng)]))
    for n in list(range(0, 10)) + [16, 17, 255]:
        out.append((f'n{n}_full', rand(n)))
        out.append((f'n{n}_small', rand(n, -2**18, 2**18)))
    # (re * re) >> 32 and (im * im) >> 32 both odd: adding the high halves before halving them adds one.
    odd = []
    while len(odd) < 2 * 64:
        v = rng.randint(INT_MIN, INT_MAX)
        if ((v * v) >> 32) & 1:
            odd.append(v)
    out.append(('odd_high_halves', odd))
    edges = [INT_MIN, INT_MAX, INT_MIN + 1, INT_MAX - 1, -2**30, 2**30, -1, 0, 1, 2, -2, 0x10000, -0x10000,
             92682, -92682, 92681, 131072]
    out.append(('edges', [a for x in edges for y in edges for a in (x, y)]))
    out.append(('all_min_n7', [INT_MIN] * 14))
    out.append(('all_max_n9', [INT_MAX] * 18))
    out.append(('zero_n12', [0] * 24))
    return out


def header(all_cases, lut, random_blocks):
    data, expected, rows, offset, max_n = [], [], [], 0, 0
    for name, values in all_cases:
        n = len(values) // 2
        rows.append(f'    {{"{name}", {offset}U, {n}U}}')
        data += values
        expected += [sqrt_q31(square_sum(values[2 * i], values[2 * i + 1]), lut) for i in range(n)]
        offset += n
        max_n = max(max_n, n)

    def q31(values, name):
        body = ',\n'.join(f'    (q31_t)0x{v & 0xFFFFFFFF:08X}' for v in values)
        return f'static const q31_t {name}[{len(values)}] = {{\n{body}\n}};\n'

    return (f'#define CMAG_Q31_MAX_N {max(max_n, 255)}U\n#define CMAG_Q31_RANDOM_BLOCKS {random_blocks}U\n'
            'typedef struct {\n    const char *name;\n    uint32_t offset;\n    uint32_t n;\n} cmag_q31_case_t;\n'
            + q31(data, 'CMAG_Q31_IN') + q31(expected, 'CMAG_Q31_EXPECTED')
            + 'static const cmag_q31_case_t CMAG_Q31_CASES[] = {\n' + ',\n'.join(rows) + '\n};\n')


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
parser.add_argument('--source', type=Path,
                    help='Upstream arm_cmplx_mag_q31.c replacing the checkout file (negative control)')
parser.add_argument('--random-blocks', type=int, default=16384,
                    help='Blocks of 255 pseudo-random elements checked on the target (default 16384)')
args = parser.parse_args()
if args.source is not None and args.source.name != Path(KERNEL).name:
    parser.error(f'--source must be a copy of {Path(KERNEL).name}')
if args.random_blocks < 0:
    parser.error('--random-blocks must not be negative')
repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
build = args.build_dir.resolve()
build.mkdir(parents=True, exist_ok=True)
all_cases = cases()
expected = (f'PASS: {len(all_cases)} arm_cmplx_mag_q31 cases and {args.random_blocks * 255} random elements '
            'bit-exact')
(build / 'cmplx_mag_q31_cases.h').write_text(header(all_cases, read_lut(repo), args.random_blocks))
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
sources = [args.source.resolve() if args.source else repo / 'Source' / KERNEL,
           repo / 'Source/FastMathFunctions/arm_sqrt_q31.c', repo / 'Source/CommonTables/arm_common_tables.c',
           here / 'mve_cmplx_mag_q31_exact.c', here / 'corstone300_console.c']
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
elf = build / 'mve_cmplx_mag_q31_exact.elf'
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
    if 'FAIL:' not in log or expected in log:
        print('negative control did not fail as expected')
        raise SystemExit(1)
    print('negative control failed as expected')
elif result.returncode or 'FAIL:' in log or expected not in log:
    raise SystemExit(1)
