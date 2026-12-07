#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Helium LDL^t f32 bounds regression (mve_mat_ldlt_f32_bounds.c) on Corstone-300 (M55).

The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. For the
negative control, pass the upstream arm_mat_ldlt_f32.c through --source: it updates the rows below each pivot in
groups of four while the first row of a group is below n, so every case with n >= 2 must access rows past the end of
L, and no other case may fail.
"""
import argparse
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNEL = 'arm_mat_ldlt_f32.c'
SIZES = (*range(1, 17), 17, 20, 23, 24, 31, 32, 33)
KINDS = ('positive-definite', 'indefinite', 'rank-deficient')
PASS = f'PASS: {len(SIZES) * len(KINDS)} MVE LDL^t f32 bounds cases'


def expected(control):
    """The result lines of an image built from the upstream kernel (control) or from the checkout."""
    if not control:
        return [PASS]
    return [f'FAIL: arm_mat_ldlt_f32 {kind} n={n} access past L' for kind in KINDS for n in SIZES if n >= 2]


def verdict(log, returncode, control):
    lines = [line.strip() for line in log.splitlines() if 'PASS:' in line or 'FAIL:' in line]
    return returncode == 0 and lines == expected(control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True, help='CMSIS/Core directory')
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path, default=REPO / 'Testing/cmake/target/corstone300_tests.ld',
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
    if args.source and (args.source.name != KERNEL or not args.source.is_file()):
        parser.error(f'--source must name an existing {KERNEL}')
    here = Path(__file__).resolve().parent
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    target = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', '-DARMCM55',
              *(f'-I{d.resolve()}' for d in (args.cmsis_core / 'Include', device / 'Include'))]
    cflags = [*target, f'-{args.opt}', '-ffast-math', '-flax-vector-conversions', '-ffunction-sections',
              '-fdata-sections', f'-I{REPO / "Include"}', f'-I{REPO / "PrivateInclude"}']
    if 'clang' in Path(args.compiler).name:
        cflags.insert(0, '--target=arm-none-eabihf')
    sources = [args.source.resolve() if args.source else REPO / 'Source/MatrixFunctions' / KERNEL,
               here / 'mve_mat_ldlt_f32_bounds.c', here / 'corstone300_console.c']
    objects = []
    for source in sources:
        objects.append(str(build / (source.stem + '.o')))
        subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', objects[-1]], check=True)
    elf = build / 'mve_mat_ldlt_f32_bounds.elf'
    linker_script = args.platform_linker.resolve()
    subprocess.run([args.linker, *target, *objects, str(device / 'Source/startup_ARMCM55.c'),
                    str(device / 'Source/system_ARMCM55.c'), f'-L{linker_script.parent}', f'-T{linker_script}',
                    '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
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
    ok = verdict(log, result.returncode, bool(args.source))
    if args.source:
        print('negative control ' + ('failed as expected' if ok else 'did not fail as expected'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
