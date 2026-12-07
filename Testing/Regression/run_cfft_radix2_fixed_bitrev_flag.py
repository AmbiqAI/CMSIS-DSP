#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the radix-2 fixed-point CFFT bitReverseFlag regression (cfft_radix2_fixed_bitrev_flag.c) on
Corstone-300 (M55).

Three images run the same 36 cases: Helium (-mcpu=cortex-m55), the DSP extension (+nomve) and plain C
(+nomve+nodsp). Each must print its PASS line and no FAIL line, and the three must print the same output hashes:
the radix-2 q15 and q31 transforms return the same bits on every path. For the negative control, pass the
upstream arm_cfft_radix2_q15.c or _q31.c, or both, through --source: every case of a replaced kernel must fail,
in every image, and no other case may.
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TYPES = ('q15', 'q31')
KERNELS = {f'arm_cfft_radix2_{t}.c': t for t in TYPES}
LIBRARY = ['TransformFunctions/arm_cfft_radix2_init_q15.c', 'TransformFunctions/arm_cfft_radix2_init_q31.c',
           'TransformFunctions/arm_bitreversal.c', 'CommonTables/arm_common_tables.c']
LENGTHS = tuple(16 << k for k in range(9))
CASES = len(LENGTHS) * 2 * len(TYPES)
# (image, -mcpu, path name printed by the image)
BUILDS = (('helium', 'cortex-m55', 'helium'), ('dsp', 'cortex-m55+nomve', 'dsp'),
          ('scalar', 'cortex-m55+nomve+nodsp', 'plain C'))
CASE_LINE = re.compile(r'CASE: (q15|q31) (forward|inverse) len (\d+) flag1 0x[0-9a-f]{8} flag0 0x[0-9a-f]{8}')


def expected(replaced, path_name):
    """The PASS/FAIL lines of an image whose kernels of the types in replaced are the upstream ones."""
    fails = [f'FAIL: {t} {d} len {n} bitReverseFlag 0 output is not in bit-reversed order'
             for n in LENGTHS for d in ('forward', 'inverse') for t in TYPES if t in replaced]
    if not fails:
        return [f'PASS: {CASES} radix-2 bitReverseFlag cases ({path_name})']
    return fails + [f'FAIL: {len(fails)} of {CASES} radix-2 bitReverseFlag cases ({path_name})']


def verdict(log, returncode, replaced, path_name):
    """True if the image ran every case and printed exactly the expected result lines."""
    lines = [line.strip() for line in log.splitlines()]
    results = [line for line in lines if line.startswith(('PASS:', 'FAIL:'))]
    cases = [line for line in lines if line.startswith('CASE:')]
    ran = len(cases) == CASES and all(CASE_LINE.fullmatch(line) for line in cases)
    # The image returns nonzero when a case fails; the UART shutdown path may report zero either way.
    return ran and results == expected(replaced, path_name) and (returncode == 0 or bool(replaced))


def hashes(log):
    return [line.strip() for line in log.splitlines() if line.strip().startswith('CASE:')]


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
    if (len(replacements) != len(args.source) or set(replacements) - set(KERNELS)
            or not all(s.is_file() for s in replacements.values())):
        parser.error(f'--source must name existing files among {sorted(KERNELS)}, each once')
    replaced = {KERNELS[k] for k in replacements}
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    sources = [replacements.get(k, REPO / 'Source/TransformFunctions' / k) for k in KERNELS]
    sources += [REPO / 'Source' / s for s in LIBRARY]
    sources += [here / 'cfft_radix2_fixed_bitrev_flag.c', here / 'corstone300_console.c']
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    ok, logs = True, {}
    for image, cpu, path_name in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        target = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', '-DARMCM55',
                  *(f'-I{d.resolve()}' for d in (args.cmsis_core / 'Include', device / 'Include'))]
        cflags = [*target, f'-{args.opt}', '-ffast-math', '-flax-vector-conversions', '-ffunction-sections',
                  '-fdata-sections', f'-I{REPO / "Include"}', f'-I{REPO / "PrivateInclude"}']
        if 'clang' in Path(args.compiler).name:
            cflags.insert(0, '--target=arm-none-eabihf')
        objects = []
        for source in sources:
            objects.append(str(build / (source.stem + '.o')))
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', objects[-1]], check=True)
        elf = build / 'cfft_radix2_fixed_bitrev_flag.elf'
        linker_script = args.platform_linker.resolve()
        subprocess.run([args.linker, *target, *objects, str(device / 'Source/startup_ARMCM55.c'),
                        str(device / 'Source/system_ARMCM55.c'), f'-L{linker_script.parent}', f'-T{linker_script}',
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
        logs[image] = log
        if not verdict(log, result.returncode, replaced, path_name):
            print(f'{image}: unexpected result')
            ok = False
    if ok and not replaced and len({tuple(hashes(log)) for log in logs.values()}) != 1:
        print('FAIL: the Helium, DSP and plain C images return different bits')
        ok = False
    if replaced:
        print('negative control ' + ('failed as expected' if ok else 'did not fail as expected'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
