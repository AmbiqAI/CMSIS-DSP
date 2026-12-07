#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the arm_weighted_average_f16 regression (mve_weighted_average_f16.c) on Corstone-300 (M55).

The Helium loop loaded eight values and weights but advanced its pointers by four. The cases hold small integer
values and weights, whose products and sums are exact in float16 in any order, so every path must return the
float16 nearest to the exact quotient (expected): blockSize 1 to 40 and either side of 64, 128 and 256, each
block followed by values a path must not read.

Two images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve, the kernel's plain C
path); each must pass. The regression compiles with the given compiler (Arm GNU or an ATfE clang) and the
library's -ffast-math, and links with an Arm GNU toolchain.

Negative control: pass an unmodified upstream arm_weighted_average_f16.c through --source. The Helium image must
then report exactly the cases the upstream loop gets wrong (upstream), and the scalar image must pass
(control_verdict).
"""
import argparse
from fractions import Fraction
import os
import random
import struct
import subprocess
from pathlib import Path

KERNEL = 'arm_weighted_average_f16.c'
FUNCTION = 'arm_weighted_average_f16'
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
LANES = 8
SIZES = list(range(1, 41)) + [63, 64, 65, 127, 128, 129, 255, 256]
# (name, values, weights, largest blockSize) of the draws: the magnitudes of the products sum to 2048 at most, where
# float16 integers are exact, even with the upstream loop's elements counted twice.
DRAWS = (('a', range(-2, 3), range(1, 3), 256), ('b', range(-16, 17), range(1, 4), 21))
# After each block: values a path must not read, and their weights.
GUARD = 8
GUARD_VALUE, GUARD_WEIGHT = 1000, 7
MAX_EXACT = 2048
INFINITY = 0x7C00


def f16_bits(value):
    return struct.unpack('<H', struct.pack('<e', value))[0]


def round_f16(x):
    """The bits of the float16 nearest to a rational, ties to even; +-inf beyond the range."""
    sign = 0x8000 if x < 0 else 0
    x = abs(x)
    if x == 0:
        return sign
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** exponent > x:
        exponent -= 1
    ulp = Fraction(2) ** (max(exponent, -14) - 10)
    quotient = x / ulp
    n = quotient.numerator // quotient.denominator
    rest = quotient - n
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and n & 1):
        n += 1
    value = n * ulp
    return sign | (INFINITY if value >= 65520 else f16_bits(float(value)))


def exact_sums(values, weights, indices):
    """The sums of products and of weights over the indices. Every partial sum, in any order, is an integer no
    larger than the sum of the magnitudes, which must be exact in float16; the weights are positive."""
    indices = list(indices)
    if any(weights[i] <= 0 for i in indices) or (
            sum(abs(values[i] * weights[i]) for i in indices) > MAX_EXACT
            or sum(weights[i] for i in indices) > MAX_EXACT):
        raise ValueError('a sum is not exact in float16 in every order')
    return sum(values[i] * weights[i] for i in indices), sum(weights[i] for i in indices)


def expected(values, weights):
    total, weight = exact_sums(values, weights, range(len(values)))
    return round_f16(Fraction(total, weight))


def upstream(values, weights):
    """The upstream Helium loop: blockSize / 8 iterations each loading eight elements and stepping by four, then
    the blockSize % 8 tail from where the pointers stopped."""
    n = len(values)
    indices = [4 * k + lane for k in range(n // LANES) for lane in range(LANES)]
    indices += range(4 * (n // LANES), 4 * (n // LANES) + n % LANES)
    total, weight = exact_sums(values, weights, indices)
    return round_f16(Fraction(total, weight))


def cases():
    """[(name, values, weights)]: one block of each size for each draw, in seeded random order of elements."""
    rng = random.Random(1616)
    out = []
    for n in SIZES:
        for name, values, weights, largest in DRAWS:
            if n > largest:
                continue
            out.append((f'n{n}{name}', [rng.choice(values) for _ in range(n)],
                        [rng.choice(weights) for _ in range(n)]))
    return out


def header(plan):
    values, weights, rows = [], [], []
    for name, v, w in plan:
        rows.append(f'    {{"{name}", {len(values)}U, {len(v)}U, 0x{expected(v, w):04X}U}}')
        values += v + [GUARD_VALUE] * GUARD
        weights += w + [GUARD_WEIGHT] * GUARD

    def array(name, items):
        words = [f'0x{f16_bits(float(x)):04X}U' for x in items]
        return (f'static const uint16_t {name}[{len(words)}] = {{\n'
                + ',\n'.join('    ' + ', '.join(words[k:k + 10]) for k in range(0, len(words), 10)) + '\n};')

    return '\n'.join([f'#define WA16_CASE_COUNT {len(plan)}U',
                      'typedef struct {\n    const char *name;\n    uint32_t offset;\n    uint32_t n;\n'
                      '    uint16_t expected;\n} wa16_case_t;',
                      array('WA16_VALUES', values), array('WA16_WEIGHTS', weights),
                      'static const wa16_case_t WA16_CASES[] = {\n' + ',\n'.join(rows) + '\n};']) + '\n'


def pass_line(case_count, image):
    return f'PASS: {case_count} weighted average cases ({image})'


def fail_line(failures, case_count):
    return f'FAIL: {FUNCTION} {failures} of {case_count} cases'


def scalar_kernel_flags(cflags):
    """The scalar image's flags for the kernel and its caller: the plain C path as the test framework's variant F
    builds it. Under -mcpu=cortex-m55+nomve Arm GNU 14.3.1 loads a float16 with the Advanced SIMD VLD1, which is
    undefined on the M55. The test itself handles float16 values as bits and is built for +nomve."""
    return ['-mcpu=cortex-m55' if f.startswith('-mcpu=') else f for f in cflags] + ['-DARM_MATH_AUTOVECTORIZE']


def verdict(image, log, plan, control):
    """None when the image's result lines are the ones required, else the reason they are not.

    Without a control both images must print their PASS line alone. With the upstream kernel the Helium image
    must print the FAIL line for exactly the cases the upstream loop gets wrong, and the scalar image must pass."""
    lines = [line.strip() for line in log.splitlines() if line.strip().startswith(('PASS:', 'FAIL:'))]
    wrong = sum(upstream(v, w) != expected(v, w) for _, v, w in plan)
    want = [fail_line(wrong, len(plan))] if control and image == 'helium' else [pass_line(len(plan), image)]
    return None if lines == want else f'printed {lines}, expected {want}'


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
    parser.add_argument('--source', type=Path,
                        help=f'Upstream {KERNEL} replacing the checkout file (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    if args.source is not None and (args.source.name != KERNEL or not args.source.is_file()):
        parser.error(f'--source must be an existing copy of {KERNEL}')
    control = args.source is not None
    kernel = args.source.resolve() if control else repo / 'Source/SupportFunctions' / KERNEL
    plan = cases()
    build_root = args.build_dir.resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    (build_root / 'weighted_average_f16_cases.h').write_text(header(plan))
    includes = [build_root, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                device / 'Include']
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    problems = []
    for image, cpu in BUILDS:
        build = build_root / image
        build.mkdir(exist_ok=True)
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        cflags += ['-I' + str(Path(i).resolve()) for i in includes]
        kernel_flags = cflags if image == 'helium' else scalar_kernel_flags(cflags)
        test = here / 'mve_weighted_average_f16.c'
        # (source, object, flags): the kernel, its caller, the test and the console.
        units = [(kernel, build / 'arm_weighted_average_f16.o', kernel_flags),
                 (test, build / 'wa16_caller.o', kernel_flags + ['-DWA16_CALLER']),
                 (test, build / 'mve_weighted_average_f16.o', cflags),
                 (here / 'corstone300_console.c', build / 'corstone300_console.o', cflags)]
        for source, obj, flags in units:
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
        elf = build / 'mve_weighted_average_f16.elf'
        subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *[str(o) for _, o, _ in units],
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
        print(f'== {image} ({cpu})\n{log}')
        # The UART shutdown path returns zero even when the test reports failure.
        reason = verdict(image, log, plan, control)
        if result.returncode:
            reason = f'model exit code {result.returncode}'
        if reason:
            problems.append(f'{image}: {reason}')
    if control:
        if problems:
            print('negative control did not fail as expected; ' + '; '.join(problems))
            return 1
        print(f'negative control failed as expected: helium {FUNCTION}; scalar passes')
        return 0
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
