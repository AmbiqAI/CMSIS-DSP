#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Helium complex q15/q31 bit-exactness regression on Corstone-300 (M55).

Checks arm_cmplx_mult_cmplx_q15, arm_cmplx_mult_cmplx_q31 and arm_cmplx_dot_prod_q31 against their scalar
formulas, computed here in Python integers: (q15_t)(((a*c) >> 17) - ((b*d) >> 17)) and the 33-bit q31 analogue,
and the 64-bit sums of ((x*y) >> 14) for the dot product. The regression compiles with the given compiler (Arm GNU
or an LLVM clang) and links with an Arm GNU toolchain. For the negative control, pass unmodified upstream copies
of the kernels through --source; each replaces the checkout's file of the same name and must make the run fail.
"""
import argparse
import os
import random
import subprocess
from pathlib import Path

KERNELS = ['ComplexMathFunctions/arm_cmplx_mult_cmplx_q15.c', 'ComplexMathFunctions/arm_cmplx_mult_cmplx_q31.c',
           'ComplexMathFunctions/arm_cmplx_dot_prod_q31.c']
Q15_MIN, Q15_MAX = -2**15, 2**15 - 1
Q31_MIN, Q31_MAX = -2**31, 2**31 - 1
LENGTHS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 255]


def wrap(value, bits):
    return (value + 2**(bits - 1)) % 2**bits - 2**(bits - 1)


def mult(a, b, shift, bits):
    out = []
    for i in range(0, len(a), 2):
        ar, ai, br, bi = a[i], a[i + 1], b[i], b[i + 1]
        out.append(wrap(((ar * br) >> shift) - ((ai * bi) >> shift), bits))
        out.append(wrap(((ar * bi) >> shift) + ((ai * br) >> shift), bits))
    return out


def dot(a, b):
    re = sum(((a[i] * b[i]) >> 14) - ((a[i + 1] * b[i + 1]) >> 14) for i in range(0, len(a), 2))
    im = sum(((a[i] * b[i + 1]) >> 14) + ((a[i + 1] * b[i]) >> 14) for i in range(0, len(a), 2))
    return wrap(re, 64), wrap(im, 64)


def edges(lo, hi, extra):
    return [lo, hi, lo + 1, hi - 1, -2, -1, 0, 1, 2] + extra + [-x for x in extra]


def cases(lo, hi, extra, seed):
    """(name, a, b) with a and b interleaved (re, im), len(a) = 2 * n."""
    rng = random.Random(seed)
    pool = edges(lo, hi, extra)

    def full(n):
        return [rng.randint(lo, hi) for _ in range(2 * n)]

    def edge(n):
        return [rng.choice(pool) for _ in range(2 * n)]

    out = []
    for n in LENGTHS:
        out.append((f'full_n{n}', full(n), full(n)))
        out.append((f'edges_n{n}', edge(n), edge(n)))
        small = max(1, hi >> 12)
        out.append((f'small_n{n}', [rng.randint(-small, small) for _ in range(2 * n)],
                    [rng.randint(-small, small) for _ in range(2 * n)]))
    # Real and imaginary parts at +-0.5 in 3.13 / 3.29, where the doubling saturated at +-0.25.
    for n in (1, 3, 4, 5):
        out.append((f'extreme_re_pos_n{n}', [lo, lo] * n, [lo, hi] * n))
        out.append((f'extreme_re_neg_n{n}', [lo, lo] * n, [hi, lo] * n))
        out.append((f'extreme_im_pos_n{n}', [lo, lo] * n, [lo, lo] * n))
        out.append((f'extreme_im_neg_n{n}', [lo, lo] * n, [hi, hi] * n))
    return out


def table(name, ctype, bits, values):
    body = ',\n'.join(f'    ({ctype})0x{v & (2**bits - 1):0{bits // 4}X}' for v in values) or '    0'
    return f'static const {ctype} {name}[{max(1, len(values))}] = {{\n{body}\n}};\n'


def kernel_tables(prefix, ctype, bits, all_cases, expected_of):
    a, b, rows, expected, offset = [], [], [], [], 0
    for name, x, y in all_cases:
        rows.append(f'    {{"{name}", {offset}U, {len(x) // 2}U}}')
        a += x
        b += y
        expected += expected_of(x, y)
        offset += len(x) // 2
    return (table(f'{prefix}_A', ctype, bits, a) + table(f'{prefix}_B', ctype, bits, b)
            + table(f'{prefix}_EXPECTED', 'q63_t' if prefix.startswith('DOT') else ctype,
                    64 if prefix.startswith('DOT') else bits, expected)
            + f'static const cmplx_case_t {prefix}_CASES[] = {{\n' + ',\n'.join(rows) + '\n};\n'
            + f'#define {prefix}_COUNT {len(rows)}U\n')


def header():
    q15 = cases(Q15_MIN, Q15_MAX, [0x100, 0x4000, 0x7FFE, 181, 23170], 15)
    q31 = cases(Q31_MIN, Q31_MAX, [0x3FFF, 0x4000, 0x4001, 0x40000000, 0x7FFFFFFE, 1518500250], 31)
    dot_cases = cases(Q31_MIN, Q31_MAX,
                      [0x1FFF, 0x2000, 0x2001, 0x3FFF, 0x4000, 0x4001, 0x6000, 0x7FFF, 0x8000, 0x40000000], 14)
    max_n = max(len(x) // 2 for _, x, _ in q15 + q31)
    text = ('typedef struct {\n    const char *name;\n    uint32_t offset;\n    uint32_t n;\n} cmplx_case_t;\n'
            f'#define CMPLX_MAX_N {max_n}U\n')
    text += kernel_tables('MULT_Q15', 'q15_t', 16, q15, lambda x, y: mult(x, y, 17, 16))
    text += kernel_tables('MULT_Q31', 'q31_t', 32, q31, lambda x, y: mult(x, y, 33, 32))
    text += kernel_tables('DOT_Q31', 'q31_t', 32, dot_cases, lambda x, y: list(dot(x, y)))
    return text, len(q15) + len(q31) + len(dot_cases)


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
parser.add_argument('--source', type=Path, action='append', default=[],
                    help='Upstream kernel replacing the checkout file of the same name (negative control)')
args = parser.parse_args()
replacements = {s.name: s.resolve() for s in args.source}
unknown = set(replacements) - {Path(k).name for k in KERNELS}
if unknown:
    parser.error(f'--source names not among the kernels: {sorted(unknown)}')
repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
build = args.build_dir.resolve()
build.mkdir(parents=True, exist_ok=True)
text, count = header()
expected = f'PASS: {count} complex q15/q31 cases bit-exact'
(build / 'cmplx_exact_cases.h').write_text(text)
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
sources = [replacements.get(Path(k).name, repo / 'Source' / k) for k in KERNELS]
sources += [here / 'mve_cmplx_q31_q15_exact.c', here / 'corstone300_console.c']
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
elf = build / 'mve_cmplx_q31_q15_exact.elf'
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
    if 'FAIL:' not in log or 'PASS:' in log:
        print('negative control did not fail as expected')
        raise SystemExit(1)
    print('negative control failed as expected')
elif result.returncode or 'FAIL:' in log or expected not in log:
    raise SystemExit(1)
