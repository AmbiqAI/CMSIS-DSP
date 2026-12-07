#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Chebyshev distance regression (chebyshev_empty.c) on Corstone-300 (M55).

arm_chebyshev_distance_f32, _f16 and _f64 must read nothing past pA and pB and return 0 for blockSize 0; for
blockSize 1 to 9 and 15 to 17 the result must be the largest |a - b|, bit for bit. Two images are built and run,
Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55 -DARM_MATH_AUTOVECTORIZE, the kernels' plain C paths: under
-mcpu=cortex-m55+nomve Arm GNU 14.3.1 loads a float16 with the Advanced SIMD VLD1, which the M55 does not have);
each must print PASS. The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an
Arm GNU toolchain.

Negative control: pass upstream kernels through --source. Every image must then print exactly the FAIL lines of
expected(): the upstream plain C float32 and float16 kernels read pA[0] and pB[0] for blockSize 0 and then run
on for 2^32 - 1 elements, and the upstream float64 kernel returns -DBL_MAX for blockSize 0, on both images.
"""
import argparse
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TYPES = ('f32', 'f16', 'f64')
KERNELS = {f'arm_chebyshev_distance_{t}.c': t for t in TYPES}
BUILDS = (('helium', []), ('scalar', ['-DARM_MATH_AUTOVECTORIZE']))
SIZES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17)
BUFFERS = ('pA', 'pB')
PASS = f'PASS: {len(BUFFERS) * len(SIZES) * len(TYPES)} Chebyshev distance cases'
F64_MINUS_MAX = 'returned 0xffefffffffffffff expected 0x0000000000000000'


def expected(image, replaced):
    """The result lines of an image whose kernels of the types in replaced are the upstream ones."""
    lines = []
    for buffer in BUFFERS:
        for t in TYPES:
            if t not in replaced:
                continue
            if t == 'f64':
                lines.append(f'FAIL: f64 blockSize=0 {buffer} {F64_MINUS_MAX}')
            elif image == 'scalar':
                lines.append(f'FAIL: {t} blockSize=0 {buffer} read past its end')
    return lines or [PASS]


def verdict(log, returncode, image, replaced):
    lines = [line.strip() for line in log.splitlines() if 'PASS:' in line or 'FAIL:' in line]
    want = expected(image, replaced)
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
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='Upstream kernel replacing the checkout file of the same name (negative control)')
    args = parser.parse_args()
    replacements = {s.name: s.resolve() for s in args.source}
    if set(replacements) - set(KERNELS) or not all(s.is_file() for s in replacements.values()):
        parser.error(f'--source must name existing files among {sorted(KERNELS)}')
    replaced = {KERNELS[k] for k in replacements}
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    target = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', '-DARMCM55',
              *(f'-I{d.resolve()}' for d in (args.cmsis_core / 'Include', device / 'Include'))]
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
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        cflags = [*target, *defines, f'-{args.opt}', '-ffast-math', '-flax-vector-conversions', '-ffunction-sections',
                  '-fdata-sections', f'-I{REPO / "Include"}', f'-I{REPO / "PrivateInclude"}', f'-I{here}']
        if 'clang' in Path(args.compiler).name:
            cflags.insert(0, '--target=arm-none-eabihf')
        # The test's model is built without -ffast-math.
        units = [(replacements.get(k, REPO / 'Source/DistanceFunctions' / k), cflags) for k in KERNELS]
        units += [(here / 'chebyshev_empty.c', cflags + ['-fno-fast-math']), (here / 'corstone300_console.c', cflags)]
        objects = []
        for source, flags in units:
            objects.append(str(build / (source.stem + '.o')))
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', objects[-1]], check=True)
        elf = build / 'chebyshev_empty.elf'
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
        good = verdict(log, result.returncode, image, replaced)
        print(f'{image}: ' + ('as expected' if good else 'NOT as expected'))
        ok = ok and good
    if replaced:
        print('negative control ' + ('failed as expected' if ok else 'did not fail as expected'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
