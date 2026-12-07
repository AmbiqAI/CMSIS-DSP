#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the boolean distance regression (boolean_distance_words.c) on Corstone-300 (M55).

The nine boolean distances must read (numberOfBools + 31) / 32 words of pA and pB and none past them, give the
counts of the documented packing and, bit for bit, the result of a call on copies padded with a word of ones. Two
images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55 -DARM_MATH_AUTOVECTORIZE, the
kernels' plain C path); each must print PASS. The regression compiles with the given compiler (Arm GNU or ATfE
clang) and links with an Arm GNU toolchain.

Negative control: pass the upstream arm_boolean_distance_template.h through --source. Both images must then print
exactly the FAIL lines of expected(): the upstream kernels read the word after the last full one when numberOfBools
is a multiple of 32, 0 included, for the counts and every distance, with either buffer at the guard.
The control needs Arm GNU, which CI's control step uses: ATfE 20.1.0 (-O3) moves the upstream load, whose value the
loop never uses there, behind the loop's test, and its upstream images pass.
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DI = REPO / 'Source/DistanceFunctions'
TEMPLATE = 'arm_boolean_distance_template.h'
DISTANCES = ('dice', 'hamming', 'jaccard', 'kulsinski', 'rogerstanimoto', 'russellrao', 'sokalmichener',
             'sokalsneath', 'yule')
KERNELS = ['arm_boolean_distance.c'] + [f'arm_{d}_distance.c' for d in DISTANCES]
BUILDS = (('helium', []), ('scalar', ['-DARM_MATH_AUTOVECTORIZE']))
SIZES = (0, 1, 31, 32, 33, 63, 64, 96, 127, 128, 129, 160, 255, 256, 257, 300)
BUFFERS = ('pA', 'pB')
PASS = f'PASS: {len(BUFFERS) * len(SIZES) * (1 + len(DISTANCES))} boolean distance cases'


def expected(upstream):
    """The result lines of an image built with the upstream template (upstream true) or the checkout's."""
    lines = [f'FAIL: {what} numberOfBools={n} {buffer} read past its end' for buffer in BUFFERS for n in SIZES
             if n % 32 == 0 for what in ('counts',) + DISTANCES]
    return lines if upstream else [PASS]


def verdict(log, returncode, upstream):
    lines = [line.strip() for line in log.splitlines() if 'PASS:' in line or 'FAIL:' in line]
    want = expected(upstream)
    return lines == want and (returncode == 0 or want != [PASS])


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
    parser.add_argument('--source', type=Path, help=f'Upstream {TEMPLATE} (negative control)')
    args = parser.parse_args()
    if args.source and (args.source.name != TEMPLATE or not args.source.is_file()):
        parser.error(f'--source must name an existing {TEMPLATE}')
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    target = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', '-DARMCM55',
              *(f'-I{d.resolve()}' for d in (args.cmsis_core / 'Include', device / 'Include'))]
    # arm_boolean_distance.c includes the template from its own directory: both are compiled from a copy.
    root = args.build_dir.resolve()
    sources = root / 'src'
    sources.mkdir(parents=True, exist_ok=True)
    for kernel in KERNELS:
        shutil.copy(DI / kernel, sources / kernel)
    shutil.copy(args.source.resolve() if args.source else DI / TEMPLATE, sources / TEMPLATE)
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    ok = True
    for image, defines in BUILDS:
        build = root / image
        build.mkdir(parents=True, exist_ok=True)
        cflags = [*target, *defines, f'-{args.opt}', '-ffast-math', '-flax-vector-conversions', '-ffunction-sections',
                  '-fdata-sections', f'-I{REPO / "Include"}', f'-I{REPO / "PrivateInclude"}', f'-I{here}']
        if 'clang' in Path(args.compiler).name:
            cflags.insert(0, '--target=arm-none-eabihf')
        units = [(sources / k, cflags) for k in KERNELS]
        units += [(REPO / 'Source/CommonTables/arm_common_tables.c', cflags),
                  (here / 'boolean_distance_words.c', cflags + ['-fno-fast-math']),
                  (here / 'corstone300_console.c', cflags)]
        objects = []
        for source, flags in units:
            objects.append(str(build / (source.stem + '.o')))
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', objects[-1]], check=True)
        elf = build / 'boolean_distance_words.elf'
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(f'== {image}\n{log}')
        good = verdict(log, result.returncode, bool(args.source))
        print(f'{image}: ' + ('as expected' if good else 'NOT as expected'))
        ok = ok and good
    if args.source:
        print('negative control ' + ('failed as expected' if ok else 'did not fail as expected'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
