#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the arm_vinverse_f16 regression (mve_vinverse_f16.c) on Corstone-300 (M55).

The Helium loop took 1/x from vrecip_hiprec_f16, a Newton iteration that returned 65504 for +-0, -inf or wrong
values for subnormals and from 2^14 up, and was one unit from the rounded reciprocal for many normals. Every path
must return 1/x rounded to float16, which this runner computes exactly for every magnitude (expected); the image
puts every float16 bit pattern through the kernel in whole vectors, mixed with the other classes, in place, and
in tails.

Two images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve, the kernel's plain C
path); each must pass. The regression compiles with the given compiler (Arm GNU or an ATfE clang) and the
library's -ffast-math, and links with an Arm GNU toolchain.

Negative control: pass an unmodified upstream arm_vinverse_f16.c through --source. The Helium image must then
report the kernel failing, with no other FAIL line and no PASS line, and the scalar image must pass
(control_verdict).
"""
import argparse
from fractions import Fraction
import os
import re
import struct
import subprocess
from pathlib import Path

KERNEL = 'arm_vinverse_f16.c'
FUNCTION = 'arm_vinverse_f16'
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
INFINITY = 0x7C00
NAN = 0x7E00
FAIL_SUMMARY = re.compile(r'FAIL: (\S+) (\d+) of 65536 inputs \((\d+) of (\d+) outputs\)')


def f16_bits(value):
    return struct.unpack('<H', struct.pack('<e', value))[0]


def f16_from_bits(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def round_f16(x):
    """The bits of the float16 nearest to a positive rational, ties to even; INFINITY beyond the range."""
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
    return INFINITY if value >= 65520 else f16_bits(float(value))


def expected(magnitude):
    """The bits of 1/x for the float16 x of these magnitude bits (0 to 0x7FFF): +inf for zero, zero for infinity,
    NAN for a NaN (any NaN is accepted)."""
    if not 0 <= magnitude <= 0x7FFF:
        raise ValueError('a magnitude has no sign bit')
    if magnitude > INFINITY:
        return NAN
    if magnitude == INFINITY:
        return 0
    if magnitude == 0:
        return INFINITY
    return round_f16(1 / Fraction(f16_from_bits(magnitude)))


def header():
    table = [expected(m) for m in range(0x8000)]
    return ('static const uint16_t VINV16_EXPECTED[32768] = {\n'
            + ',\n'.join('    ' + ', '.join(f'0x{v:04X}U' for v in table[k:k + 10]) for k in range(0, 0x8000, 10))
            + '\n};\n')


def pass_line(image):
    return f'PASS: 65536 vinverse inputs ({image})'


def scalar_kernel_flags(cflags):
    """The scalar image's flags for the kernel: its plain C path as the test framework's variant F builds it.
    Under -mcpu=cortex-m55+nomve Arm GNU 14.3.1 loads a float16 with the Advanced SIMD VLD1, which is undefined
    on the M55. The test itself handles float16 values as bits and is built for +nomve."""
    return ['-mcpu=cortex-m55' if f.startswith('-mcpu=') else f for f in cflags] + ['-DARM_MATH_AUTOVECTORIZE']


def verdict(image, log, control):
    """None when the image's result lines are the ones required, else the reason they are not.

    Without a control both images must print their PASS line alone. With the upstream kernel, which differs in
    its Helium path only, the Helium image must print the kernel's summary FAIL line with failing inputs, no other
    FAIL line and no PASS line, and the scalar image must pass."""
    lines = [line.strip() for line in log.splitlines() if line.strip().startswith(('PASS:', 'FAIL:'))]
    if not control or image != 'helium':
        return None if lines == [pass_line(image)] else f'printed {lines}, expected {[pass_line(image)]}'
    matches = [FAIL_SUMMARY.fullmatch(x) for x in lines]
    if len(lines) != 1 or matches[0] is None or matches[0].group(1) != FUNCTION:
        return f'printed {lines}, expected one {FUNCTION} summary'
    if int(matches[0].group(2)) == 0:
        return 'no input failed'
    return None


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
    kernel = args.source.resolve() if control else repo / 'Source/FastMathFunctions' / KERNEL
    build_root = args.build_dir.resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    (build_root / 'vinverse_f16_table.h').write_text(header())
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
        # (source, object, flags): the kernel, the test and the console.
        units = [(kernel, build / 'arm_vinverse_f16.o', kernel_flags),
                 (here / 'mve_vinverse_f16.c', build / 'mve_vinverse_f16.o', cflags),
                 (here / 'corstone300_console.c', build / 'corstone300_console.o', cflags)]
        for source, obj, flags in units:
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
        elf = build / 'mve_vinverse_f16.elf'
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(f'== {image} ({cpu})\n{log}')
        # The UART shutdown path returns zero even when the test reports failure.
        reason = verdict(image, log, control)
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
