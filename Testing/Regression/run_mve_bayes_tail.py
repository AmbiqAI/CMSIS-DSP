#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Gaussian Bayes tail regression (mve_bayes_tail.c) on Corstone-300 (M55).

The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. For the
negative control, pass the upstream arm_gaussian_naive_bayes_predict_f32.c or _f16.c, or both, through --source:
every case of a replaced kernel must read past the guarded buffer, and no other case may fail.
"""
import argparse
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LANES = {'f32': 4, 'f16': 8}
KERNELS = {f'arm_gaussian_naive_bayes_predict_{t}.c': t for t in LANES}
LIBRARY = ['FastMathFunctions/arm_vlog_f32.c', 'FastMathFunctions/arm_vlog_f16.c',
           'StatisticsFunctions/arm_max_f32.c', 'StatisticsFunctions/arm_max_f16.c',
           'CommonTables/arm_common_tables.c', 'CommonTables/arm_common_tables_f16.c']
PASS = 'PASS: 60 Gaussian Bayes tail cases'


def expected(replaced):
    """The result lines of an image whose kernels of the types in replaced are the upstream ones."""
    return [f'FAIL: {t} vectorDimension={n} {buffer} read past its end' for buffer in ('input', 'theta', 'sigma')
            for t, lanes in LANES.items() if t in replaced for n in range(1, 2 * lanes) if n % lanes] or [PASS]


def verdict(log, returncode, replaced):
    lines = [line.strip() for line in log.splitlines() if 'PASS:' in line or 'FAIL:' in line]
    return returncode == 0 and lines == expected(replaced)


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
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='Upstream kernel replacing the checkout file of the same name (negative control)')
    args = parser.parse_args()
    replacements = {s.name: s.resolve() for s in args.source}
    if set(replacements) - set(KERNELS) or not all(s.is_file() for s in replacements.values()):
        parser.error(f'--source must name existing files among {sorted(KERNELS)}')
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
    sources = [replacements.get(k, REPO / 'Source/BayesFunctions' / k) for k in KERNELS]
    sources += [REPO / 'Source' / s for s in LIBRARY] + [here / 'mve_bayes_tail.c', here / 'corstone300_console.c']
    objects = []
    for source in sources:
        objects.append(str(build / (source.stem + '.o')))
        subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', objects[-1]], check=True)
    elf = build / 'mve_bayes_tail.elf'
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
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    log = result.stdout + result.stderr
    (build / 'run.log').write_text(log)
    print(log)
    ok = verdict(log, result.returncode, {KERNELS[k] for k in replacements})
    if replacements:
        print('negative control ' + ('failed as expected' if ok else 'did not fail as expected'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
