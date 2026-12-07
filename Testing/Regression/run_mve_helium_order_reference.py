#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the helium-order host reference regression on Corstone-300 (M55).

helia-core-tester records the cortex-m55 goldens of four float kernels from plain C sources that round and sum
as their Helium paths do (Testing/hct/host_reference/helium_order, the host reference built with
CMSISDSP_HOST_REFERENCE_ORDER=helium), because the plain C kernels sum in another order and differ by more than
the float tolerance on wide inputs. This regression holds those sources to the Helium kernels: the image links
each one next to its kernel as helium_order_<kernel>, runs both on the same random inputs (normal floats of
either sign, exponents -12 to 12, and one pass with exponents -112 to -88, where every product is a signed
zero) and requires the same bits in every output element and, for the biquad cascade, in its final state. The
biquad's coefficients are below 0.5 in magnitude outside the tiny pass, and its Helium kernel and model both read
the coefficients arm_biquad_cascade_df1_mve_init_f32 writes.

The kernels are built as hct builds the library, with -ffast-math and -fno-associative-math (Testing/hct/target):
the sources stand for the order the Helium code is written in, which a compiler free to reassociate may change.
The plain C sources are built without fast math, as the host reference builds them. The regression compiles with
the given compiler (Arm GNU or an ATfE clang) and links with an Arm GNU toolchain.

Negative control (--control source-order): the plain C kernels of Source/ take the place of the helium-order
sources (the plain C biquad cascade reading the coefficients as given). The image must then report every kernel
failing and no PASS line (control_verdict).
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

# (family directory under Source/, kernel)
KERNELS = (('ComplexMathFunctions', 'arm_cmplx_mult_cmplx_f32'),
           ('MatrixFunctions', 'arm_mat_vec_mult_f32'),
           ('MatrixFunctions', 'arm_mat_cmplx_mult_f32'),
           ('FilteringFunctions', 'arm_biquad_cascade_df1_f32'))
# Built with the kernels: arm_biquad_cascade_df1_mve_init_f32.
SUPPORT = (('FilteringFunctions', 'arm_biquad_cascade_df1_init_f32'),)
CONTROLS = ('source-order',)
SEEDS = 3
TINY_PASSES = 1
# Per pass: lengths 1 to 24 and six longer ones; 9 x 13 shapes and three larger; 6^3 shapes less 1x1x1 and five larger;
# 1 to 8 stages by blocks of 1 to 20 and four larger filters.
CASES = (SEEDS + TINY_PASSES) * ((24 + 6) + (9 * 13 + 3) + (6 ** 3 - 1 + 5) + (8 * 20 + 4))
FAIL_SUMMARY = re.compile(r'FAIL: (\S+) (\d+) of (\d+) cases \((\d+) of (\d+) elements\)')
PASS_LINE = re.compile(r'PASS: (\d+) helium-order cases, (\d+) elements')
# The host reference's floating-point flags (Testing/hct/host_reference/CMakeLists.txt) that exist on the target.
MODEL_FLAGS = ['-O2', '-fno-fast-math', '-ffp-contract=fast']


def model_flags(is_clang):
    return MODEL_FLAGS + (['-fno-vectorize', '-fno-slp-vectorize'] if is_clang
                          else ['-fno-tree-vectorize', '-fno-tree-slp-vectorize'])


def verdict(log):
    """None when a normal run passed, else the reason it did not."""
    lines = [line.strip() for line in log.splitlines()]
    fails = [x for x in lines if x.startswith('FAIL:')]
    passes = [PASS_LINE.fullmatch(x) for x in lines if x.startswith('PASS:')]
    if fails:
        return f'reported {fails[0]}'
    if len(passes) != 1 or passes[0] is None:
        return 'no PASS line'
    if int(passes[0].group(1)) != CASES:
        return f'ran {passes[0].group(1)} cases, expected {CASES}'
    if int(passes[0].group(2)) == 0:
        return 'compared no element'
    return None


def control_verdict(log):
    """None when the negative control's image behaved as required, else the reason it did not: one summary FAIL
    line for each kernel, with failing cases and elements, no other FAIL line and no PASS line."""
    lines = [line.strip() for line in log.splitlines()]
    fails = [x for x in lines if x.startswith('FAIL:')]
    if any(x.startswith('PASS:') for x in lines):
        return 'reported PASS'
    matches = [FAIL_SUMMARY.fullmatch(x) for x in fails]
    other = [x for x, m in zip(fails, matches) if m is None]
    if other:
        return f'unexpected FAIL lines: {other}'
    named = sorted(m.group(1) for m in matches)
    if named != sorted(kernel for _, kernel in KERNELS):
        return f'failing kernels {named}, expected every one of {[k for _, k in KERNELS]}'
    if any(int(m.group(2)) == 0 or int(m.group(4)) == 0 for m in matches):
        return 'a kernel failed no case or no element'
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
                        help='Build the negative control instead; the run then succeeds only if every kernel fails')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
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
    # (source, object, flags): the Helium kernels, what they are compared with, the test and the console.
    units = [(repo / 'Source' / family / f'{kernel}.c', build / f'{kernel}.o', kernel_flags)
             for family, kernel in KERNELS + SUPPORT]
    for family, kernel in KERNELS:
        rename = [f'-D{kernel}=helium_order_{kernel}']
        if args.control == 'source-order':
            units.append((repo / 'Source' / family / f'{kernel}.c', build / f'helium_order_{kernel}.o',
                          common + model_flags(is_clang) + rename + ['-DARM_MATH_AUTOVECTORIZE']))
        else:
            units.append((models / f'{kernel}.c', build / f'helium_order_{kernel}.o',
                          common + model_flags(is_clang) + rename + ['-DCMSISDSP_HOST_REFERENCE_ORDER_HELIUM']))
    control = ['-DHELIUM_ORDER_CONTROL_SOURCE_ORDER'] if args.control == 'source-order' else []
    units += [(here / 'mve_helium_order_reference.c', build / 'mve_helium_order_reference.o',
               common + ['-O2'] + control),
              (here / 'corstone300_console.c', build / 'corstone300_console.o', common + ['-O2'])]
    for source, obj, flags in units:
        subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
    elf = build / 'mve_helium_order_reference.elf'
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
        print(f'negative control {args.control} failed as expected: every kernel differs from its plain C path')
        return 0
    reason = verdict(log) or ('the model exited non-zero' if result.returncode else None)
    if reason:
        print(f'did not pass: {reason}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
