#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the standalone fixed-point matrix-tail regression on Corstone-300 (M55)."""
import argparse
import os
from pathlib import Path
import subprocess

# Negative controls (regression_checks.h): compile-time define for each; a
# control run succeeds only if the test reports a failure.
CONTROLS = {
    'sparse-read-32': '-DREGRESSION_SPARSE_READ_BYTES=32',
    'sparse-read-far': '-DREGRESSION_SPARSE_READ_FAR',
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cmsis-core', type=Path, required=True, help='CMSIS/Core directory')
parser.add_argument('--cortex-dfp', type=Path, required=True)
parser.add_argument('--platform-linker', type=Path,
                    default=Path(__file__).resolve().parents[2] / 'Testing/cmake/target/corstone300_tests.ld',
                    help='Linker script (default: the Corstone-300 layout of Testing/cmake/target)')
model = parser.add_mutually_exclusive_group(required=True)
model.add_argument('--fvp-root', type=Path, help='Corstone-300 model package root')
model.add_argument('--fvp', type=Path, help='FVP_Corstone_SSE-300_Ethos-U55 executable (instead of --fvp-root)')
parser.add_argument('--compiler', default='arm-none-eabi-gcc')
parser.add_argument('--build-dir', type=Path, required=True)
parser.add_argument('--datatype', choices=['q7', 'q15', 'q31', 'all'], default='all',
                    help='Compile and run one kernel only (default: all three)')
parser.add_argument('--matrix-source', type=Path,
                    help='Optional upstream source for the selected datatype, for the negative control')
parser.add_argument('--control', choices=sorted(CONTROLS),
                    help='Build a negative control instead; the run then succeeds only if the test fails')
args = parser.parse_args()
if args.matrix_source and args.datatype == 'all':
    parser.error('--matrix-source requires --datatype q7, q15, or q31')
types = ['q7', 'q15', 'q31'] if args.datatype == 'all' else [args.datatype]
repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
build = args.build_dir.resolve()
build.mkdir(parents=True, exist_ok=True)
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
sources = [args.matrix_source if args.matrix_source else repo / f'Source/MatrixFunctions/arm_mat_vec_mult_{t}.c'
           for t in types]
elf = build / 'mve_matvec_tail_fixed.elf'
cmd = [args.compiler, '-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard',
       '-O3', '-ffast-math', '-flax-vector-conversions', '-ffunction-sections',
       '-fdata-sections', '-DARMCM55', '-DDISABLEFLOAT16']
if args.control:
    cmd += [CONTROLS[args.control]]
cmd += [f'-DMATVEC_TEST_{t.upper()}={int(t in types)}' for t in ('q7', 'q15', 'q31')]
for include in [repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include']:
    cmd += ['-I' + str(include.resolve())]
cmd += [str(here / 'mve_matvec_tail_fixed.c'), str(here / 'corstone300_console.c'),
        *[str(s.resolve()) for s in sources], str(device / 'Source/startup_ARMCM55.c'),
        str(device / 'Source/system_ARMCM55.c'),
        '-L' + str(args.platform_linker.resolve().parent), '-T' + str(args.platform_linker.resolve()),
        '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)]
subprocess.run(cmd, check=True)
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
expected = f'PASS: {119 * len(types)} MVE fixed-point matrix-tail cases'
if args.control or args.matrix_source:
    if 'FAIL:' not in log or expected in log:
        print(f'control {args.control} did not fail as expected' if args.control
              else 'negative control did not fail as expected')
        raise SystemExit(1)
    print(f'control {args.control} failed as expected' if args.control
          else 'negative control failed as expected')
elif result.returncode or 'FAIL:' in log or expected not in log:
    raise SystemExit(1)
