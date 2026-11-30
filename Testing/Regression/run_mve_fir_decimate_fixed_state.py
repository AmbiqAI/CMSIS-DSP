#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the standalone Q15/Q31 FIR decimator state regression on Corstone-300 (M55).

Compiles with the given compiler (Arm GNU, or ATfE clang with
--target=arm-none-eabihf) and links with Arm GNU.
"""
import argparse
import os
from pathlib import Path
import subprocess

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
parser.add_argument('--datatype', choices=['q15', 'q31', 'all'], default='all',
                    help='Compile and run one kernel only (default: both)')
parser.add_argument('--decimate-source', type=Path,
                    help='Optional upstream arm_fir_decimate_<type>.c for the selected datatype, for the negative control')
args = parser.parse_args()
if args.decimate_source and args.datatype == 'all':
    parser.error('--decimate-source requires --datatype q15 or q31')
types = ['q15', 'q31'] if args.datatype == 'all' else [args.datatype]
repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
build = args.build_dir.resolve()
build.mkdir(parents=True, exist_ok=True)
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
kernels = [args.decimate_source or repo / f'Source/FilteringFunctions/arm_fir_decimate_{t}.c' for t in types]
kernels += [repo / f'Source/FilteringFunctions/arm_fir_decimate_init_{t}.c' for t in types]
cflags = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
          '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55', '-DDISABLEFLOAT16']
cflags += [f'-DDECIM_TEST_{t.upper()}={int(t in types)}' for t in ('q15', 'q31')]
if 'clang' in Path(args.compiler).name:
    cflags = ['--target=arm-none-eabihf'] + cflags
for include in [repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include']:
    cflags += ['-I' + str(include.resolve())]
objects = []
for src in [here / 'mve_fir_decimate_fixed_state.c', here / 'corstone300_console.c', *[k.resolve() for k in kernels]]:
    obj = build / (src.stem + '.o')
    subprocess.run([args.compiler, *cflags, '-c', str(src), '-o', str(obj)], check=True)
    objects.append(str(obj))
elf = build / 'mve_fir_decimate_fixed_state.elf'
subprocess.run([args.linker, '-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', *objects,
                str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'), '-I' + str(device / 'Include'),
                '-L' + str(args.platform_linker.resolve().parent),
                '-T' + str(args.platform_linker.resolve()), '--specs=nosys.specs', '-Wl,--gc-sections',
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
# The UART shutdown path returns zero even when the test reports failure.
if args.decimate_source:
    if 'FAIL:' not in log or f'PASS: {900 * len(types)} MVE fixed-point decimator state cases' in log:
        print('negative control did not fail as expected')
        raise SystemExit(1)
    print('negative control failed as expected')
elif result.returncode or 'FAIL:' in log or f'PASS: {900 * len(types)} MVE fixed-point decimator state cases' not in log:
    raise SystemExit(1)
