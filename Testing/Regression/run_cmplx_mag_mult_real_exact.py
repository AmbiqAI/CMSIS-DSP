#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the ComplexMath bit-exact regression on Corstone-300: arm_cmplx_mult_real_q31,
arm_cmplx_mag_squared_q15, arm_cmplx_mag_squared_q31 and arm_cmplx_mag_fast_q15 against their plain C results.

Expected outputs are computed here in Python integers: sat32((c * r) >> 31) for the complex-by-real multiply,
(re^2 + im^2) >> 17 and (re^2 >> 33) + (im^2 >> 33) for the squared magnitudes, and arm_sqrt_q15 of the Q15
squared magnitude, emulated with its 16-bit truncations, for the fast magnitude. Four images are built and run on
the Cortex-M55 model: Helium (-mcpu=cortex-m55), the DSP-extension path with and without ARM_MATH_LOOPUNROLL
(-mcpu=cortex-m55+nomve), and the kernels compiled for Cortex-M4 with ARM_MATH_LOOPUNROLL, linked with the
+nomve start-up. The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU
toolchain. For the negative control, pass earlier copies of the kernels through --source; each replaces the
checkout's file of the same name, and the run must then report FAIL: and no PASS line in every image.
"""
import argparse
import os
import random
import subprocess
from pathlib import Path

KERNELS = ['ComplexMathFunctions/arm_cmplx_mult_real_q31.c', 'ComplexMathFunctions/arm_cmplx_mag_squared_q15.c',
           'ComplexMathFunctions/arm_cmplx_mag_squared_q31.c', 'ComplexMathFunctions/arm_cmplx_mag_fast_q15.c',
           'FastMathFunctions/arm_sqrt_q15.c', 'CommonTables/arm_common_tables.c']
M4_FLAGS = ['-mcpu=cortex-m4', '-mfpu=fpv4-sp-d16']
# name, -mcpu of the image, extra definitions, flags for the kernels (None: those of the image)
BUILDS = (('helium', 'cortex-m55', [], None),
          ('dsp', 'cortex-m55+nomve', ['-DARM_MATH_LOOPUNROLL'], None),
          ('dsp_rolled', 'cortex-m55+nomve', [], None),
          ('m4', 'cortex-m55+nomve', ['-DARM_MATH_LOOPUNROLL'], M4_FLAGS))
Q15_MIN, Q15_MAX = -2**15, 2**15 - 1
Q31_MIN, Q31_MAX = -2**31, 2**31 - 1
MAX_N = 257
LENGTHS = list(range(0, 18)) + [31, 32, 33, 255, 256, 257]
EDGES15 = [Q15_MIN, Q15_MIN + 1, -16385, -16384, -1, 0, 1, 16383, 16384, Q15_MAX - 1, Q15_MAX]
EDGES31 = [Q31_MIN, Q31_MIN + 1, -2**30 - 1, -2**30, -3, -1, 0, 1, 3, 2**30, Q31_MAX - 1, Q31_MAX]
SET_NAMES = ['edges', 'all_min', 'full_scale', 'random', 'random_small']
# kernels x sets x lengths, plus two sweeps for each Q15 kernel
EXPECTED_CASES = 4 * len(SET_NAMES) * len(LENGTHS) + 4
SQRT_LUT = [8192, 7327, 6689, 6193, 5793, 5461, 5181, 4940, 4730, 4544, 4379, 4230, 4096, 3974, 3862, 3759]


def s16(v):
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


def sqrt_q15(x):
    """arm_sqrt_q15, with the truncation of each assignment to q15_t."""
    if x <= 0:
        return 0
    sign_bits = 15 - x.bit_length()
    number = s16(x << (sign_bits & ~1))
    var1 = SQRT_LUT[(number >> 11) - 4]
    for _ in range(3):
        temp = s16((var1 * var1) >> 12)
        temp = s16((number * temp) >> 15)
        temp = s16(0x3000 - temp)
        var1 = s16((var1 * temp) >> 13)
    var1 = s16((number * var1) >> 12)
    return var1 >> (sign_bits >> 1)


def sat32(v):
    return max(Q31_MIN, min(Q31_MAX, v))


def input_sets(rng):
    """Per set: Q15 complex, Q31 complex, Q31 real, each MAX_N samples."""
    q15, q31, real = {}, {}, {}
    # The first samples are the known failures: (-32768, -32768); 1 and INT32_MIN times -1.
    q15['edges'] = [Q15_MIN, Q15_MIN] + [v for i in range(1, MAX_N) for v in
                                         (EDGES15[i % len(EDGES15)], EDGES15[(5 * i + 3) % len(EDGES15)])]
    q31['edges'] = [1, Q31_MIN] + [v for i in range(1, MAX_N) for v in
                                   (EDGES31[i % len(EDGES31)], EDGES31[(5 * i + 3) % len(EDGES31)])]
    real['edges'] = [-1] + [EDGES31[(7 * i + 1) % len(EDGES31)] for i in range(1, MAX_N)]
    q15['all_min'] = [Q15_MIN] * (2 * MAX_N)
    q31['all_min'] = [Q31_MIN] * (2 * MAX_N)
    real['all_min'] = [Q31_MIN] * MAX_N
    q15['full_scale'] = [Q15_MAX if (i // 2 + i) % 3 else Q15_MIN for i in range(2 * MAX_N)]
    q31['full_scale'] = [Q31_MAX if (i // 2 + i) % 3 else Q31_MIN for i in range(2 * MAX_N)]
    real['full_scale'] = [Q31_MIN if i % 2 else Q31_MAX for i in range(MAX_N)]
    q15['random'] = [EDGES15[i % len(EDGES15)] if i % 4 == 3 else rng.randint(Q15_MIN, Q15_MAX)
                     for i in range(2 * MAX_N)]
    q31['random'] = [EDGES31[i % len(EDGES31)] if i % 4 == 3 else rng.randint(Q31_MIN, Q31_MAX)
                     for i in range(2 * MAX_N)]
    real['random'] = [rng.randint(Q31_MIN, Q31_MAX) for _ in range(MAX_N)]
    q15['random_small'] = [rng.randint(-512, 512) for _ in range(2 * MAX_N)]
    q31['random_small'] = [rng.randint(-2**17, 2**17) for _ in range(2 * MAX_N)]
    real['random_small'] = [rng.randint(-2**16, 2**16) for _ in range(MAX_N)]
    return q15, q31, real


def literal(v):
    if v == Q31_MIN:
        return '(-2147483647 - 1)'
    if v == Q15_MIN:
        return '(-32767 - 1)'
    return str(v)


def array2d(ctype, name, rows, width):
    body = ',\n'.join('    {' + ', '.join(literal(v) for v in row) + '}' for row in rows)
    return f'static const {ctype} {name}[{len(rows)}][{width}] = {{\n{body}\n}};\n'


def header(build):
    q15, q31, real = input_sets(random.Random(7))
    q15_rows = [q15[s] for s in SET_NAMES]
    q31_rows = [q31[s] for s in SET_NAMES]
    real_rows = [real[s] for s in SET_NAMES]
    mult_real = [[sat32((c[k] * r[k // 2]) >> 31) for k in range(2 * MAX_N)] for c, r in zip(q31_rows, real_rows)]
    sq15 = [[(c[2 * k] ** 2 + c[2 * k + 1] ** 2) >> 17 for k in range(MAX_N)] for c in q15_rows]
    fast15 = [[sqrt_q15(v) for v in row] for row in sq15]
    sq31 = [[(c[2 * k] ** 2 >> 33) + (c[2 * k + 1] ** 2 >> 33) for k in range(MAX_N)] for c in q31_rows]
    sqrt_table = ',\n'.join('    ' + ', '.join(str(sqrt_q15(v)) for v in range(i, min(i + 16, 16385)))
                            for i in range(0, 16385, 16))
    names = ', '.join(f'"{s}"' for s in SET_NAMES)
    lengths = ', '.join(str(n) for n in LENGTHS)
    return (f'#define CMPLX_BUILD "{build}"\n#define CMPLX_MAX_N {MAX_N}u\n#define CMPLX_SETS {len(SET_NAMES)}u\n'
            f'#define CMPLX_LENGTHS {len(LENGTHS)}u\n'
            f'static const uint16_t CMPLX_LENGTH[] = {{{lengths}}};\n'
            f'static const char *const CMPLX_SET_NAME[] = {{{names}}};\n'
            + array2d('q15_t', 'CMPLX_Q15_IN', q15_rows, 2 * MAX_N)
            + array2d('q15_t', 'CMPLX_Q15_MAG_SQUARED', sq15, MAX_N)
            + array2d('q15_t', 'CMPLX_Q15_MAG_FAST', fast15, MAX_N)
            + array2d('q31_t', 'CMPLX_Q31_CMPLX', q31_rows, 2 * MAX_N)
            + array2d('q31_t', 'CMPLX_Q31_REAL', real_rows, MAX_N)
            + array2d('q31_t', 'CMPLX_Q31_MULT_REAL', mult_real, 2 * MAX_N)
            + array2d('q31_t', 'CMPLX_Q31_MAG_SQUARED', sq31, MAX_N)
            + f'static const q15_t CMPLX_SQRT_Q15[16385] = {{\n{sqrt_table}\n}};\n')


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
kernel_sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in KERNELS]
test_sources = [here / 'cmplx_mag_mult_real_exact.c', here / 'corstone300_console.c']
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
logs = []
for build_name, cpu, defines, kernel_cpu in BUILDS:
    build = args.build_dir.resolve() / build_name
    build.mkdir(parents=True, exist_ok=True)
    (build / 'cmplx_exact_cases.h').write_text(header(build_name))
    common = ['-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math', '-flax-vector-conversions',
              '-ffunction-sections', '-fdata-sections', '-DARMCM55', *defines]
    if is_clang:
        common = ['--target=arm-none-eabihf'] + common
    for include in [build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                    device / 'Include']:
        common += ['-I' + str(include.resolve())]
    objects = []
    for sources, cpu_flags in ((kernel_sources, kernel_cpu or [f'-mcpu={cpu}']), (test_sources, [f'-mcpu={cpu}'])):
        for source in sources:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cpu_flags, *common, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
    elf = build / 'cmplx_mag_mult_real_exact.elf'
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
    expected = f'PASS: {EXPECTED_CASES} ComplexMath exact cases ({build_name})'
    # The UART shutdown path returns zero even when the test reports failure.
    if result.returncode or 'FAIL:' in log or expected not in log:
        failed = True
    logs.append(log)
if args.source:
    # A negative control succeeds only when every image reports FAIL: and none prints a PASS line.
    if all('FAIL:' in log for log in logs) and not any('PASS:' in log for log in logs):
        print('negative control failed as expected')
        raise SystemExit(0)
    print('negative control did not fail as expected')
    raise SystemExit(1)
raise SystemExit(1 if failed else 0)
