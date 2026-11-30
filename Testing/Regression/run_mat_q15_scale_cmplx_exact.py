#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Q15 matrix scale and complex-multiply bit-exact regression on Corstone-300 (M55).

Expected outputs are computed here in Python integers: arm_mat_scale_q15 is sat16((x * scale) >> (15 - shift)),
arm_mat_cmplx_mult_q15 is sat16(sum >> 15) of the exact sums of the complex products. Two images are built and
run: one with Helium (-mcpu=cortex-m55) and one on the scalar DSP-extension path (-mcpu=cortex-m55+nomve); each
checks both kernels. The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an
Arm GNU toolchain. For the negative control, pass an earlier copy of arm_mat_scale_q15.c or
arm_mat_cmplx_mult_q15.c through --source; it replaces the checkout's file of the same name and must make the
build that runs its faulty path fail.
"""
import argparse
import os
import random
import subprocess
from pathlib import Path

KERNELS = ['MatrixFunctions/arm_mat_scale_q15.c', 'MatrixFunctions/arm_mat_cmplx_mult_q15.c',
           'MatrixFunctions/arm_mat_init_q15.c']
BUILDS = (('helium', 'cortex-m55'), ('dsp', 'cortex-m55+nomve'))
Q15_MIN, Q15_MAX = -2**15, 2**15 - 1
SHIFTS = (-16, -3, -1, 0, 1, 2, 7, 15)
FRACTS = (-32768, -32767, -1, 0, 1, 16384, 32767, 12345)
SCALE_SHAPES = [(1, n) for n in range(1, 18)] + [(8, 9), (16, 17)]
SCALE_COUNT = max(r * c for r, c in SCALE_SHAPES)
CMPLX_SHAPES = [('all_min', 1, 1, 1), ('all_min', 3, 4, 2), ('all_min', 2, 5, 3)] + [
    ('mixed', m, k, n) for m, k, n in ((1, 1, 1), (1, 2, 1), (2, 3, 2), (3, 3, 3), (4, 5, 3), (2, 8, 3), (5, 7, 3),
                                       (8, 9, 7))]
EDGES = [Q15_MIN, Q15_MIN + 1, -16385, -16384, -1, 0, 1, 16383, 16384, Q15_MAX - 1, Q15_MAX]
EXPECTED_CASES = len(SHIFTS) * len(FRACTS) * len(SCALE_SHAPES) + len(CMPLX_SHAPES)


def sat16(v):
    return max(Q15_MIN, min(Q15_MAX, v))


def array(ctype, name, items):
    body = ',\n'.join(f'    {v}' if v != Q15_MIN else '    (-32767 - 1)' for v in items) or '    0'
    return f'static const {ctype} {name}[{max(len(items), 1)}] = {{\n{body}\n}};\n'


def header(build):
    rng = random.Random(7)
    scale_in = EDGES + [rng.randint(Q15_MIN, Q15_MAX) for _ in range(SCALE_COUNT - len(EDGES))]
    pairs = [(f, s) for s in SHIFTS for f in FRACTS]
    scale_expected = [sat16((x * f) >> (15 - s)) for f, s in pairs for x in scale_in]
    a_all, b_all, e_all, offsets = [], [], [], []
    for name, m, k, n in CMPLX_SHAPES:
        if name == 'all_min':
            a = [Q15_MIN] * (2 * m * k)
            b = [Q15_MIN] * (2 * k * n)
        else:
            a = [EDGES[i % len(EDGES)] if i % 3 == 0 else rng.randint(Q15_MIN, Q15_MAX) for i in range(2 * m * k)]
            b = [EDGES[(i * 5) % len(EDGES)] if i % 4 == 0 else rng.randint(Q15_MIN, Q15_MAX) for i in range(2 * k * n)]
        out = []
        for i in range(m):
            for j in range(n):
                re = sum(a[2 * (i * k + t)] * b[2 * (t * n + j)] - a[2 * (i * k + t) + 1] * b[2 * (t * n + j) + 1]
                         for t in range(k))
                im = sum(a[2 * (i * k + t)] * b[2 * (t * n + j) + 1] + a[2 * (i * k + t) + 1] * b[2 * (t * n + j)]
                         for t in range(k))
                out += [sat16(re >> 15), sat16(im >> 15)]
        offsets.append((len(a_all), len(b_all), len(e_all)))
        a_all += a
        b_all += b
        e_all += out
    max_out = max(SCALE_COUNT, max(2 * m * n for _, m, _, n in CMPLX_SHAPES))
    max_scratch = max(2 * k * n for _, _, k, n in CMPLX_SHAPES)
    shapes = ', '.join(f'{{{r}, {c}}}' for r, c in SCALE_SHAPES)
    cshapes = ', '.join(f'{{{m}, {k}, {n}}}' for _, m, k, n in CMPLX_SHAPES)
    coffs = ', '.join(f'{{{x}, {y}, {z}}}' for x, y, z in offsets)
    names = ', '.join(f'"{name}"' for name, *_ in CMPLX_SHAPES)
    return (f'#define MAT_Q15_BUILD "{build}"\n#define MAT_Q15_MAX_OUT {max_out}u\n'
            f'#define MAT_Q15_MAX_SCRATCH {max_scratch}u\n#define MAT_Q15_SCALE_COUNT {SCALE_COUNT}u\n'
            f'#define MAT_Q15_SCALE_PAIRS {len(pairs)}u\n#define MAT_Q15_CMPLX_CASES {len(CMPLX_SHAPES)}u\n'
            f'static const uint16_t MAT_Q15_SCALE_SHAPES[][2] = {{{shapes}}};\n'
            f'static const uint16_t MAT_Q15_CMPLX_SHAPES[][3] = {{{cshapes}}};\n'
            f'static const uint32_t MAT_Q15_CMPLX_OFFSETS[][3] = {{{coffs}}};\n'
            f'static const char *const MAT_Q15_CMPLX_NAMES[] = {{{names}}};\n'
            + array('q15_t', 'MAT_Q15_SCALE_FRACT', [f for f, _ in pairs])
            + array('int32_t', 'MAT_Q15_SCALE_SHIFT', [s for _, s in pairs])
            + array('q15_t', 'MAT_Q15_SCALE_IN', scale_in) + array('q15_t', 'MAT_Q15_SCALE_EXPECTED', scale_expected)
            + array('q15_t', 'MAT_Q15_CMPLX_A', a_all) + array('q15_t', 'MAT_Q15_CMPLX_B', b_all)
            + array('q15_t', 'MAT_Q15_CMPLX_EXPECTED', e_all))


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
                    help='Earlier kernel replacing the checkout file of the same name (negative control)')
args = parser.parse_args()
repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
replacements = {s.name: s.resolve() for s in args.source}
unknown = set(replacements) - {Path(s).name for s in KERNELS}
if unknown:
    parser.error(f'--source names not among the kernels: {sorted(unknown)}')
sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in KERNELS]
sources += [here / 'mat_q15_scale_cmplx_exact.c', here / 'corstone300_console.c']
is_clang = 'clang' in Path(args.compiler).name
env = os.environ.copy()
if args.fvp_root:
    fvp = args.fvp_root.resolve()
    env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
        ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
    model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
else:
    model_exe = args.fvp.resolve()
failed = False
control_failed = False
for build_name, cpu in BUILDS:
    build = args.build_dir.resolve() / build_name
    build.mkdir(parents=True, exist_ok=True)
    (build / 'mat_q15_cases.h').write_text(header(build_name))
    cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
              '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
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
    elf = build / 'mat_q15_scale_cmplx_exact.elf'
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
    expected = f'PASS: {EXPECTED_CASES} Q15 matrix scale and complex-multiply cases ({build_name})'
    # The UART shutdown path returns zero even when the test reports failure.
    if result.returncode or 'FAIL:' in log or expected not in log:
        failed = True
    if 'FAIL:' in log and expected not in log:
        control_failed = True
if args.source:
    # A negative control succeeds when the image that runs the replaced kernel's faulty path fails.
    if not control_failed:
        print('negative control did not fail as expected')
        raise SystemExit(1)
    print('negative control failed as expected')
    raise SystemExit(0)
raise SystemExit(1 if failed else 0)
