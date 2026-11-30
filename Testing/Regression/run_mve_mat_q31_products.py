#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the MVE Q31 matrix-product regression (arm_mat_mult_q31, arm_mat_mult_opt_q31,
arm_mat_cmplx_mult_q31) on Corstone-300 (M55).

Expected results are computed here in Python integers with the scalar paths' semantics: the exact sum of
products wrapped to 64 bits and shifted right by 31, then truncated to 32 bits for the real products and
saturated to 1.31 for the complex one. The regression compiles with the given compiler (Arm GNU or ATfE clang)
and links with an Arm GNU toolchain. For the negative control, pass unmodified upstream copies of the kernels
through --source; each replaces the checkout's file of the same name and must make the run fail.
"""
import argparse
import os
import random
import subprocess
from pathlib import Path

KERNELS = ['MatrixFunctions/arm_mat_mult_q31.c', 'MatrixFunctions/arm_mat_mult_opt_q31.c',
           'MatrixFunctions/arm_mat_cmplx_mult_q31.c']
# arm_mat_mult_opt_q31 transposes B into its state with this.
SUPPORT = ['MatrixFunctions/arm_mat_trans_q31.c']
INT_MIN, INT_MAX = -2**31, 2**31 - 1
# rows x inner x cols. The squares 2..4 take the Helium special cases; the rest take the generic path.
REAL_SHAPES = sorted({(r, k, c) for r in range(1, 6) for k in range(1, 6) for c in range(1, 6)}
                     | {(8, 9, 7), (16, 17, 9), (9, 9, 9), (8, 8, 8), (5, 7, 3)})
CMPLX_SHAPES = sorted({(r, k, c) for r in range(1, 5) for k in range(1, 5) for c in range(1, 5)}
                      | {(5, 5, 5), (5, 7, 3), (8, 9, 7)})
KINDS = ['small', 'edges', 'full']
EDGES = [INT_MIN, INT_MIN, INT_MIN, INT_MAX, INT_MAX, INT_MIN + 1, -1, 0, 1, 2**30, -2**30]
EXPECTED = f'PASS: {len(KINDS) * (2 * len(REAL_SHAPES) + len(CMPLX_SHAPES))} MVE Q31 matrix-product cases'


def wrap64(value):
    return (value + 2**63) % 2**64 - 2**63


def wrap32(value):
    return (value + 2**31) % 2**32 - 2**31


def clip32(value):
    return max(INT_MIN, min(INT_MAX, value))


def values(rng, kind, count):
    if kind == 'small':
        return [rng.randint(-3, 3) for _ in range(count)]
    if kind == 'edges':
        return [rng.choice(EDGES) for _ in range(count)]
    return [rng.randint(INT_MIN, INT_MAX) for _ in range(count)]


def real_product(a, b, r, k, c):
    return [wrap32(wrap64(sum(a[i * k + j] * b[j * c + o] for j in range(k))) >> 31)
            for i in range(r) for o in range(c)]


def cmplx_product(a, b, r, k, c):
    out = []
    for i in range(r):
        for o in range(c):
            re = im = 0
            for j in range(k):
                ar, ai = a[2 * (i * k + j)], a[2 * (i * k + j) + 1]
                br, bi = b[2 * (j * c + o)], b[2 * (j * c + o) + 1]
                re += ar * br - ai * bi
                im += ar * bi + ai * br
            out += [clip32(wrap64(re) >> 31), clip32(wrap64(im) >> 31)]
    return out


def cases(prefix, shapes, dim, product, rng):
    pools = {'A': [], 'B': [], 'EXPECTED': []}
    rows = []
    for r, k, c in shapes:
        for kind in KINDS:
            a = values(rng, kind, r * k * dim)
            b = values(rng, kind, k * c * dim)
            rows.append(f'    {{{r}, {k}, {c}, "{kind}", {len(pools["A"])}, {len(pools["B"])}, '
                        f'{len(pools["EXPECTED"])}}}')
            pools['EXPECTED'] += product(a, b, r, k, c)
            pools['A'] += a
            pools['B'] += b

    def q31(name, data):
        body = ',\n'.join(f'    (q31_t)0x{v & 0xFFFFFFFF:08X}' for v in data)
        return f'static const q31_t MAT_Q31_{prefix}_{name}[{len(data)}] = {{\n{body}\n}};\n'

    return (f'#define MAT_Q31_{prefix}_COUNT {len(rows)}u\n'
            f'static const mat_q31_case MAT_Q31_{prefix}[{len(rows)}] = {{\n' + ',\n'.join(rows) + '\n};\n'
            + ''.join(q31(name, data) for name, data in pools.items()))


def header():
    rng = random.Random(11)
    max_out = max([r * c for r, _, c in REAL_SHAPES] + [2 * r * c for r, _, c in CMPLX_SHAPES])
    max_state = max(k * c for _, k, c in REAL_SHAPES)
    return ('typedef struct {\n    uint16_t rows, inner, cols;\n    const char *kind;\n'
            '    uint32_t a, b, expected;\n} mat_q31_case;\n'
            f'#define MAT_Q31_MAX_OUT {max_out}u\n#define MAT_Q31_MAX_STATE {max_state}u\n'
            + cases('REAL', REAL_SHAPES, 1, real_product, rng)
            + cases('CMPLX', CMPLX_SHAPES, 2, cmplx_product, rng))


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
(build / 'mat_q31_cases.h').write_text(header())
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
replacements = {s.name: s.resolve() for s in args.source}
unknown = set(replacements) - {Path(s).name for s in KERNELS}
if unknown:
    parser.error(f'--source names not among the kernels: {sorted(unknown)}')
sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in KERNELS]
sources += [repo / 'Source' / s for s in SUPPORT]
sources += [here / 'mve_mat_q31_products.c', here / 'corstone300_console.c']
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
elf = build / 'mve_mat_q31_products.elf'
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
result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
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
