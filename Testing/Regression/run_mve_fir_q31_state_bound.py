#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the arm_fir_q31 state-bound regression on Corstone-300 (M55).

Every case places the state buffer, of exactly the documented length, the input block and the coefficients
against MPU guards, initializes an instance and makes two calls with the init blockSize. The expected outputs come
from the integer model of run_mve_q31_filter_exact.py, so they are exact. Two images are built and run, Helium
(-mcpu=cortex-m55, state of numTaps + blockSize - 1 samples after 8 * ceil(blockSize / 4) temporary words) and
scalar (-mcpu=cortex-m55+nomve, numTaps + blockSize - 1 samples); each must pass. The regression compiles with the
given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. For the negative control, pass an
unmodified upstream arm_fir_q31.c through --source; only the Helium image is built and it must report cases that
touch memory outside the documented buffers.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_q31_filter_exact as q31f  # noqa: E402

KERNEL = 'FilteringFunctions/arm_fir_q31.c'
INIT = 'FilteringFunctions/arm_fir_init_q31.c'
TAPS = tuple(range(1, 41))
# 0, around one and two vectors of four, and around the 16- and 32-sample block sizes; 32 with 29-32 taps is the
# only block size here that reaches the 29-32 tap path.
SIZES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 34, 35)
BUILDS = (('helium', 'cortex-m55', 1), ('scalar', 'cortex-m55+nomve', 0))
BOUND_FAILURE = r'FAIL: arm_fir_q31 \d+ of \d+ cases touch memory outside the documented buffers'


def cases(x, c):
    """Rows of (0, numTaps, 0, blockSize, x offset, c offset, expected) for both input pools of the model."""
    rows = []
    for base in (0, 1):
        xb, cb = base * q31f.POOL, base * q31f.CPOOL
        for k, (taps, n) in enumerate((taps, n) for taps in TAPS for n in SIZES):
            xo, co = xb + (k * 7) % 41, cb + (k * 3) % 13
            if xo + 2 * n > xb + q31f.POOL or co + taps > cb + q31f.CPOOL:
                raise ValueError(f'case numTaps={taps} blockSize={n} leaves its pool')
            rows.append((0, taps, 0, n, xo, co, q31f.fir(c[co:], x[xo:], taps, n)))
    return rows


def verdict(log, returncode, image, count, control):
    """True when the run is acceptable: a pass, or for a control the bound failure and no pass."""
    lines = [line.strip() for line in log.splitlines()]
    if control:
        return any(re.fullmatch(BOUND_FAILURE, line) for line in lines) and 'PASS:' not in log
    return returncode == 0 and 'FAIL:' not in log and f'PASS: {count} FIR q31 state-bound cases ({image})' in lines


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
                        help='Upstream arm_fir_q31.c replacing the checkout file (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    if args.source and (args.source.name != Path(KERNEL).name or not args.source.is_file()):
        parser.error(f'--source must be an existing {Path(KERNEL).name}')
    x_pool, c_pool = q31f.pools()
    rows = cases(x_pool, c_pool)
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    kernel = args.source.resolve() if args.source else repo / 'Source' / KERNEL
    sources = [kernel, repo / 'Source' / INIT, here / 'mve_fir_q31_state_bound.c', here / 'corstone300_console.c']
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    # The upstream kernel's out-of-bounds accesses are in its Helium path, so a control builds only that image.
    builds = BUILDS[:1] if args.source else BUILDS
    failed = False
    for image, cpu, helium in builds:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'fir_q31_state_cases.h').write_text(q31f.header(x_pool, c_pool, rows))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DFIRQ31_IMAGE="{image}"', f'-DFIRQ31_EXPECT_HELIUM={helium}']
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
        elf = build / 'mve_fir_q31_state_bound.elf'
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
        # The UART shutdown path returns zero even when the test reports failure.
        ok = verdict(log, result.returncode, image, len(rows), bool(args.source))
        if args.source:
            if not ok:
                print('negative control did not fail as expected: no case reported outside its buffers')
                raise SystemExit(1)
            print('negative control failed as expected')
        elif not ok:
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
