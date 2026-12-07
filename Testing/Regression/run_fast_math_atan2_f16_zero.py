#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the zero-operand regression of arm_atan2_f16 (fast_math_atan2_f16_zero.c) on Corstone-300 (M55).

For x < 0 and y = -0 arm_atan2_f16 returned +pi: under the library's -ffast-math (-fno-signed-zeros) Arm GNU drops
its signbit(y) test. The cases: (+-0, x < 0) gives +-PIF16, (+-0, +-0) returns ARM_MATH_NANINF and leaves the
output untouched, (+-1.25, +-0) gives +-PI16HALF. arm_atan2_f16 has one path, plain C, built here for
-mcpu=cortex-m55: under +nomve Arm GNU 14.3.1 cannot run scalar float16 code.

Negative control: pass an unmodified upstream arm_atan2_f16.c through --source. With Arm GNU the image must then
print a FAIL line for exactly the (-0, x < 0) cases, each with +PIF16, and nothing else (verdict). With ATfE clang,
which keeps the signbit(y) test, the upstream kernel passes, so its control expects the PASS line.
"""
import argparse
import os
import struct
import subprocess
from pathlib import Path

KERNEL = 'arm_atan2_f16.c'
SUCCESS, NANINF = 0, -4
PIF16, PI16HALF = 0x4248, 0x3E49  # 3.14f16 and 1.571f16, the kernel's constants
CANARY = 0x5A5A
ZEROS = (0x0000, 0x8000)
# x < 0: the smallest subnormal, the smallest normal, -1, -2.5 and the largest finite value.
NEGATIVE_X = (0x8001, 0x8400, 0xBC00, 0xC100, 0xFBFF)
ONE_AND_A_QUARTER = 0x3D00  # 1.25


def f16_bits(value):
    return struct.unpack('<H', struct.pack('<e', value))[0]


def cases():
    """[(y, x, status, result)] in bits."""
    out = [(y, x, SUCCESS, PIF16 | (y & 0x8000)) for y in ZEROS for x in NEGATIVE_X]
    out += [(y, x, NANINF, CANARY) for y in ZEROS for x in ZEROS]
    out += [(ONE_AND_A_QUARTER | s, x, SUCCESS, PI16HALF | s) for s in ZEROS for x in ZEROS]
    return out


def header(plan):
    rows = ',\n'.join(f'    {{0x{y:04X}U, 0x{x:04X}U, {s}, 0x{r:04X}U}}' for y, x, s, r in plan)
    return (f'#define AT16_CASE_COUNT {len(plan)}U\n'
            'typedef struct {\n    uint16_t y;\n    uint16_t x;\n    int32_t status;\n    uint16_t result;\n'
            '} at16_case_t;\n'
            f'static const at16_case_t AT16_CASES[] = {{\n{rows}\n}};\n')


def pass_line(plan):
    return f'PASS: {len(plan)} atan2_f16 zero-operand cases'


def fail_line(y, x, status, result, got_status, got):
    return (f'FAIL: atan2_f16 (0x{y:04X}, 0x{x:04X}): expected {status} 0x{result:04X}, '
            f'got {got_status} 0x{got:04X}')


def upstream_failures(plan):
    """The lines of the upstream kernel built by Arm GNU, which returns +PIF16 for (-0, x < 0)."""
    return [fail_line(y, x, s, r, s, PIF16) for y, x, s, r in plan if y == 0x8000 and x in NEGATIVE_X]


def verdict(log, plan, control, clang):
    """None when the result lines are the ones required, else the reason they are not."""
    lines = [line.strip() for line in log.splitlines() if line.strip().startswith(('PASS:', 'FAIL:'))]
    want = upstream_failures(plan) if control and not clang else [pass_line(plan)]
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
    kernel = args.source.resolve() if control else repo / 'Source/FastMathFunctions' / KERNEL
    plan = cases()
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    (build / 'atan2_f16_zero_cases.h').write_text(header(plan))
    is_clang = 'clang' in Path(args.compiler).name
    target = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard']
    cflags = [*target, f'-{args.opt}', '-ffast-math', '-flax-vector-conversions', '-ffunction-sections',
              '-fdata-sections', '-DARMCM55']
    if is_clang:
        cflags = ['--target=arm-none-eabihf'] + cflags
    cflags += ['-I' + str(Path(i).resolve()) for i in (build, repo / 'Include', repo / 'PrivateInclude',
                                                        args.cmsis_core / 'Include', device / 'Include')]
    units = [(kernel, build / 'arm_atan2_f16.o'),
             (here / 'fast_math_atan2_f16_zero.c', build / 'fast_math_atan2_f16_zero.o'),
             (here / 'corstone300_console.c', build / 'corstone300_console.o')]
    for source, obj in units:
        subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
    elf = build / 'fast_math_atan2_f16_zero.elf'
    linker_script = args.platform_linker.resolve()
    subprocess.run([args.linker, *target, *[str(o) for _, o in units], str(device / 'Source/startup_ARMCM55.c'),
                    str(device / 'Source/system_ARMCM55.c'), '-DARMCM55',
                    '-I' + str(args.cmsis_core.resolve() / 'Include'), '-I' + str(device / 'Include'),
                    f'-L{linker_script.parent}', f'-T{linker_script}', '--specs=nosys.specs', '-Wl,--gc-sections',
                    '-lm', '-o', str(elf)], check=True)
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
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    log = result.stdout + result.stderr
    (build / 'run.log').write_text(log)
    print(log)
    reason = f'model exit code {result.returncode}' if result.returncode else verdict(log, plan, control, is_clang)
    if control:
        print('negative control ' + ('failed as expected' if reason is None else f'did not fail as expected: {reason}'))
    elif reason:
        print(reason)
    return 1 if reason else 0


if __name__ == '__main__':
    raise SystemExit(main())
