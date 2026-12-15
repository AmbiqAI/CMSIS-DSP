#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the scalar arm_cmplx_mag_f32 bit-exact regression on Corstone-300.

The kernel and cmplx_mag_f32_reference.c (Arm's one-sample loop) are compiled with the same flags and their outputs
compared bit for bit. Five images run on the Cortex-M55 model: the kernel compiled for Cortex-M4
(-mcpu=cortex-m4 -mfpu=fpv4-sp-d16, ARM_MATH_LOOPUNROLL), linked with the +nomve start-up, and for
-mcpu=cortex-m55+nomve, each with -ffast-math and with -fno-fast-math -ffp-contract=off, and the +nomve path
without ARM_MATH_LOOPUNROLL (-ffast-math). The -ffast-math images leave out NaN and infinite inputs. It compiles
with the given compiler (Arm GNU or ATfE clang) and links with Arm GNU.
Arm's own file passes by design. Two negative controls edit a copy of the checkout file: --control no-nan-fixup
removes the deferred NaN fix-up, and --control fused forms the first sum of each block with fmaf (one rounding
instead of two). Each succeeds only when both -fno-fast-math images report FAIL: and no PASS line; the
-ffast-math images have no NaN inputs and may contract the reference too.
"""
import argparse
import os
import subprocess
from pathlib import Path

KERNEL = 'ComplexMathFunctions/arm_cmplx_mag_f32.c'
M4_FLAGS = ['-mcpu=cortex-m4', '-mfpu=fpv4-sp-d16']
FAST = ['-ffast-math']
STRICT = ['-fno-fast-math', '-ffp-contract=off']
UNROLL = ['-DARM_MATH_LOOPUNROLL']
# name, -mcpu of the image, definitions, flags of the kernel and reference (None: those of the image), math flags
BUILDS = (('m4', 'cortex-m55+nomve', UNROLL, M4_FLAGS, FAST),
          ('m4_strict', 'cortex-m55+nomve', UNROLL, M4_FLAGS, STRICT),
          ('dsp', 'cortex-m55+nomve', UNROLL, None, FAST),
          ('dsp_strict', 'cortex-m55+nomve', UNROLL, None, STRICT),
          ('dsp_rolled', 'cortex-m55+nomve', [], None, FAST))
# Runs per image: -ffast-math images leave out the 45 runs with a NaN at each position of lengths 1-9.
EXPECTED_RUNS = {FAST[0]: 40, STRICT[0]: 85}
# --control: the text replaced in a copy of the kernel, and its replacement
CONTROLS = {'no-nan-fixup': ('if (arm_cmplx_mag_isnan_f32(nanCheck))', 'if (0)'),
            'fused': ('sum0 = (pSrc[0] * pSrc[0]) + (pSrc[1] * pSrc[1]);',
                      'sum0 = fmaf(pSrc[0], pSrc[0], pSrc[1] * pSrc[1]);')}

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
parser.add_argument('--control', choices=sorted(CONTROLS), action='append', default=[],
                    help='negative control built from the checkout file; repeat to run several, each must fail')
args = parser.parse_args()
repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
checkout_kernel = (repo / 'Source' / KERNEL).resolve()
is_clang = 'clang' in Path(args.compiler).name
env = os.environ.copy()
if args.fvp_root:
    fvp = args.fvp_root.resolve()
    env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
        ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
    model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
else:
    model_exe = args.fvp.resolve()


def run_images(kernel, build_root):
    """Build and run every image; returns whether any failed and the logs of the -fno-fast-math images."""
    failed = False
    strict_logs = []
    for build_name, cpu, defines, kernel_cpu, math in BUILDS:
        build = build_root / build_name
        build.mkdir(parents=True, exist_ok=True)
        common = ['-mthumb', '-mfloat-abi=hard', f'-{args.opt}', *math, '-ffunction-sections', '-fdata-sections',
                  '-DARMCM55', f'-DCMPLX_MAG_BUILD="{build_name}"', *defines]
        if is_clang:
            common = ['--target=arm-none-eabihf'] + common
        for include in [repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include']:
            common += ['-I' + str(include.resolve())]
        objects = []
        kernel_flags = kernel_cpu or [f'-mcpu={cpu}']
        for source, cpu_flags in ((kernel, kernel_flags), (here / 'cmplx_mag_f32_reference.c', kernel_flags),
                                  (here / 'cmplx_mag_f32_exact.c', [f'-mcpu={cpu}']),
                                  (here / 'corstone300_console.c', [f'-mcpu={cpu}'])):
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cpu_flags, *common, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'cmplx_mag_f32_exact.elf'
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
        expected = (f'PASS: {EXPECTED_RUNS[math[0]]} arm_cmplx_mag_f32 runs bit-identical to the reference '
                    f'({build_name})')
        # The UART shutdown path returns zero even when the test reports failure.
        if result.returncode or 'FAIL:' in log or expected not in log:
            failed = True
        if math is STRICT:
            strict_logs.append(log)
    return failed, strict_logs


if not args.control:
    failed, _ = run_images(checkout_kernel, args.build_dir.resolve())
    raise SystemExit(1 if failed else 0)
text = checkout_kernel.read_text()
missed = []
for name in args.control:
    old, new = CONTROLS[name]
    if text.count(old) != 1:
        parser.error(f'{checkout_kernel} does not contain this text once: {old}')
    root = args.build_dir.resolve() / name
    root.mkdir(parents=True, exist_ok=True)
    kernel = root / f'arm_cmplx_mag_f32_{name.replace("-", "_")}.c'
    kernel.write_text(text.replace(old, new))
    _, strict_logs = run_images(kernel, root)
    if not all('FAIL:' in log and 'PASS:' not in log for log in strict_logs):
        missed.append(name)
if missed:
    print(f'negative control did not fail as expected: {", ".join(missed)}')
    raise SystemExit(1)
print('negative control failed as expected')
raise SystemExit(0)
