#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check that a bare-metal Arm GNU consumer linking CMSISDSP alone links the C library math it needs.

The consumer calls arm_std_f64, which calls sqrt(), and is built with FASTBUILD, whose aggregate objects also
call log() and logf(); without libm among CMSISDSP's usage requirements the link fails with undefined
references to them. Run from a checkout before the change, the same command must fail.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cmsis-core', type=Path, required=True, help='CMSIS/Core directory')
parser.add_argument('--cpu', action='append', default=[], help='CPU to build for (default: cortex-m55, cortex-m4)')
args = parser.parse_args()
source = Path(__file__).resolve().parent / 'cmake_libm'
failed = False
with tempfile.TemporaryDirectory(prefix='cmsis-libm-consumer-') as tmp:
    for cpu in args.cpu or ['cortex-m55', 'cortex-m4']:
        build = Path(tmp) / cpu
        configure = ['cmake', '-S', str(source), '-B', str(build), '-DCMAKE_BUILD_TYPE=Release',
                     '-DCMAKE_TOOLCHAIN_FILE=' + str(source / 'arm-none-eabi-gcc.cmake'), f'-DLIBM_CPU={cpu}',
                     '-DCMSISCORE=' + str(args.cmsis_core.resolve()), '-DFASTBUILD=ON', '-DDISABLEFLOAT16=ON']
        steps = [configure, ['cmake', '--build', str(build), '--target', 'consumer', '-j8']]
        for step in steps:
            result = subprocess.run(step, capture_output=True, text=True)
            if result.returncode:
                print(result.stdout[-4000:] + result.stderr[-4000:])
                print(f'FAIL: {cpu}: {" ".join(step[:2])} failed')
                failed = True
                break
        else:
            print(f'PASS: {cpu} consumer links CMSISDSP alone', flush=True)
raise SystemExit(1 if failed else 0)
