#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the fixed-point FFT host reference regression on Corstone-300 (M55).

The Helium fixed-point FFTs round at other places than the plain C and DSP paths, which agree with each other, so
helia-core-tester records their cortex-m55 goldens from plain C sources that round as Helium does
(Testing/hct/host_reference/helium_order). This regression links each source next to its kernel as
helium_order_<kernel> and requires the same bits in every element, at every length, in both directions and with and
without bit reversal. The kernels are built as hct builds the library, the sources as the host reference does.

Negative control (--control planted): the image changes one element of every model's output. It must then report
every case of every kernel failing and no PASS line (control_verdict).
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

from run_mve_helium_order_reference import model_flags

# (family directory under Source/, kernel)
KERNELS = tuple(('TransformFunctions', f'arm_{kind}_{t}') for t in ('q15', 'q31') for kind in ('cfft', 'rfft'))
# What the kernels call, under Source/.
LIBRARY = tuple(f'TransformFunctions/arm_{kind}_init_{t}.c' for t in ('q15', 'q31') for kind in ('cfft', 'rfft')) + (
    'BasicMathFunctions/arm_shift_q15.c', 'BasicMathFunctions/arm_shift_q31.c',
    'CommonTables/arm_common_tables.c', 'CommonTables/arm_const_structs.c', 'CommonTables/arm_mve_tables.c')
CONTROLS = ('planted',)
# 9 lengths, 2 directions with and without bit reversal, 5 kinds of input.
CASES_PER_KERNEL = 9 * 4 * 5
FAIL_SUMMARY = re.compile(r'FAIL: (\S+) (\d+) of (\d+) cases \((\d+) of (\d+) elements\)')
PASS_LINE = re.compile(r'PASS: (\d+) fixed-point FFT cases, (\d+) elements')


def verdict(log):
    """None when a normal run passed, else the reason it did not."""
    lines = [line.strip() for line in log.splitlines()]
    fails = [x for x in lines if x.startswith('FAIL:')]
    passes = [PASS_LINE.fullmatch(x) for x in lines if x.startswith('PASS:')]
    if fails:
        return f'reported {fails[0]}'
    if len(passes) != 1 or passes[0] is None:
        return 'no PASS line'
    if int(passes[0].group(1)) != CASES_PER_KERNEL * len(KERNELS):
        return f'ran {passes[0].group(1)} cases, expected {CASES_PER_KERNEL * len(KERNELS)}'
    if int(passes[0].group(2)) == 0:
        return 'compared no element'
    return None


def control_verdict(log):
    """None when the negative control's image behaved as required, else the reason it did not."""
    lines = [line.strip() for line in log.splitlines()]
    if any(x.startswith('PASS:') for x in lines):
        return 'reported PASS'
    fails = [x for x in lines if x.startswith('FAIL:')]
    matches = [FAIL_SUMMARY.fullmatch(x) for x in fails]
    other = [x for x, m in zip(fails, matches) if m is None]
    if other:
        return f'unexpected FAIL lines: {other}'
    if sorted(m.group(1) for m in matches) != sorted(kernel for _, kernel in KERNELS):
        return f'failing kernels {[m.group(1) for m in matches]}, expected each of {[k for _, k in KERNELS]} once'
    if any(int(m.group(2)) != CASES_PER_KERNEL or int(m.group(3)) != CASES_PER_KERNEL for m in matches):
        return 'a kernel did not fail every case'
    return None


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
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3', help='The kernels\' level')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--control', choices=CONTROLS,
                        help='Build the negative control instead; the run then succeeds only if every case fails')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    models = repo / 'Testing/hct/host_reference/helium_order'
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    is_clang = 'clang' in Path(args.compiler).name
    target = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard']
    common = (['--target=arm-none-eabihf'] if is_clang else []) + target + [
        '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55', '-DDISABLEFLOAT16']
    common += ['-I' + str(Path(i).resolve()) for i in (repo / 'Include', repo / 'PrivateInclude',
                                                       args.cmsis_core / 'Include', device / 'Include')]
    kernel_flags = common + [f'-{args.opt}', '-ffast-math', '-fno-associative-math']
    planted = ['-DPLANT_DIFFERENCE'] if args.control else []
    units = [(repo / 'Source' / family / f'{kernel}.c', build / f'{kernel}.o', kernel_flags)
             for family, kernel in KERNELS]
    units += [(repo / 'Source' / name, build / f'{Path(name).stem}.o', kernel_flags) for name in LIBRARY]
    # Every kernel name, so that the real models call the complex models.
    renamed = [f'-D{kernel}=helium_order_{kernel}' for _, kernel in KERNELS]
    units += [(models / f'{kernel}.c', build / f'helium_order_{kernel}.o',
               common + model_flags(is_clang)
               + renamed + ['-DCMSISDSP_HOST_REFERENCE_ORDER_HELIUM'])
              for _, kernel in KERNELS]
    units += [(here / 'mve_fixed_fft_reference.c', build / 'mve_fixed_fft_reference.o', common + ['-O2'] + planted),
              (here / 'corstone300_console.c', build / 'corstone300_console.o', common + ['-O2'])]
    for source, obj, flags in units:
        subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
    elf = build / 'mve_fixed_fft_reference.elf'
    subprocess.run([args.linker, *target, *[str(o) for _, o, _ in units],
                    str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                    '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'), '-I' + str(device / 'Include'),
                    '-L' + str(args.platform_linker.resolve().parent), '-T' + str(args.platform_linker.resolve()),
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
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    log = result.stdout + result.stderr
    (build / 'run.log').write_text(log)
    print(log)
    # The UART shutdown path returns zero even when the test reports failure.
    if args.control:
        reason = control_verdict(log)
        if reason:
            print(f'negative control {args.control} did not fail as expected: {reason}')
            return 1
        print(f'negative control {args.control} failed as expected: every case of every kernel')
        return 0
    reason = verdict(log) or ('the model exited non-zero' if result.returncode else None)
    if reason:
        print(f'did not pass: {reason}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
