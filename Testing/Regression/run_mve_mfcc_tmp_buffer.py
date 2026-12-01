#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the MFCC buffer regression (arm_mfcc_f32, arm_mfcc_f16, arm_mfcc_q31, arm_mfcc_q15) on Corstone-300
(M55).

Every case gives a kernel a pTmp of exactly the documented length between MPU guards (see
mve_mfcc_tmp_buffer.c) and makes two calls on one instance. The cases are every fftLen from 32 to 4096 with two
synthetic mel filter banks, one that stops below the Nyquist bin and one that ends on it, and the three
configurations of Arm's MFCC suites (fftLen 256, 512 and 1024), each with three pairs of inputs. The float kernels
must also give, bit for bit, the outputs of the image's reference, which is the upstream sequence of library calls
on a pTmp twice as long. The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an
Arm GNU toolchain. Two images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve);
each must pass. Built with Arm GNU, the scalar image leaves the f16 kernel out (see image_types).

For the negative control, pass unmodified upstream copies of arm_mfcc_f32.c and arm_mfcc_f16.c through --source;
each replaces the checkout's file of the same name. Both images must then report every case of a replaced kernel
as reaching fftLen elements past pTmp (control_verdict): the f32 kernel without writing them and with an output
that differs from the reference exactly when the bank uses the Nyquist bin, the f16 kernel writing two of them
and with the reference's output.
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

S = 'Source/'
BM, CT, CM, FM = S + 'BasicMathFunctions/', S + 'CommonTables/', S + 'ComplexMathFunctions/', S + 'FastMathFunctions/'
MA, ST, TR = S + 'MatrixFunctions/', S + 'StatisticsFunctions/', S + 'TransformFunctions/'
TYPES = ('f32', 'f16', 'q31', 'q15')
FLOAT_TYPES = TYPES[:2]
KERNELS = [TR + f'arm_mfcc_{t}.c' for t in FLOAT_TYPES]
LIBRARY = (
    [TR + f'arm_mfcc_{t}.c' for t in TYPES[2:]] + [TR + f'arm_mfcc_init_{t}.c' for t in TYPES]
    + [TR + f'arm_rfft_fast_{k}{t}.c' for t in FLOAT_TYPES for k in ('', 'init_')]
    + [TR + f'arm_rfft_{k}{t}.c' for t in TYPES[2:] for k in ('', 'init_')]
    + [TR + f'arm_cfft_{k}{t}.c' for t in TYPES for k in ('', 'init_')]
    + [TR + f for f in ('arm_cfft_radix8_f32.c', 'arm_cfft_radix8_f16.c', 'arm_cfft_radix4_q31.c',
                        'arm_cfft_radix4_q15.c', 'arm_cfft_radix4_f16.c', 'arm_bitreversal2.c', 'arm_bitreversal_f16.c',
                        'arm_transform_buffer_sizes.c')]
    + [CT + f for f in ('arm_common_tables.c', 'arm_const_structs.c', 'arm_mve_tables.c', 'arm_common_tables_f16.c',
                        'arm_const_structs_f16.c', 'arm_mve_tables_f16.c')]
    + [ST + f'arm_absmax_{t}.c' for t in TYPES]
    + [BM + f'arm_{k}_{t}.c' for k in ('scale', 'mult', 'dot_prod') for t in TYPES]
    + [BM + f for f in ('arm_offset_f32.c', 'arm_offset_f16.c', 'arm_offset_q31.c', 'arm_shift_q31.c',
                        'arm_shift_q15.c', 'arm_abs_q31.c', 'arm_abs_q15.c')]
    + [CM + f'arm_cmplx_mag_{t}.c' for t in TYPES]
    + [FM + f for f in ('arm_vlog_f32.c', 'arm_vlog_f16.c', 'arm_vlog_q31.c', 'arm_divide_q31.c', 'arm_divide_q15.c',
                        'arm_sqrt_q31.c', 'arm_sqrt_q15.c')]
    + [MA + f'arm_mat_vec_mult_{t}.c' for t in TYPES]
)
TEST_DATA = ['Testing/Source/Tests/mfccdata.c', 'Testing/Source/Tests/mfccdata_f16.c']
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
LENGTHS = (32, 64, 128, 256, 512, 1024, 2048, 4096)
# The synthetic banks end one bin below the Nyquist bin (as the banks Arm's generator writes do) and on it; 'arm'
# is the configuration of Arm's MFCC suites for the length.
BANKS = ('low', 'nyquist', 'arm')
ARM_LENGTHS = (256, 512, 1024)
INPUTS = ('noise,alternating', 'alternating,zero', 'zero,noise')
# Elements the upstream kernels write past pTmp; both reach fftLen elements past it.
UPSTREAM_WRITTEN = {'f32': 0, 'f16': 2}


def image_types(image, is_clang):
    """The kernels an image runs. For a CPU with FP16 but without MVE, Arm GNU 14.3.1 loads and stores __fp16
    with vld1.16/vst1.16, Advanced SIMD instructions the Cortex-M55 does not have, so its scalar image faults in
    any float16 code; ATfE uses vldr.16/vstr.16."""
    return TYPES if image == 'helium' or is_clang else tuple(t for t in TYPES if t != 'f16')


def plan(kinds=TYPES):
    """The cases of the given kernels: (kernel, bank, inputs, fftLen), the first three as indices."""
    cases = []
    for k, kind in enumerate(TYPES):
        if kind not in kinds:
            continue
        for n in LENGTHS:
            for b, bank in enumerate(BANKS):
                if bank == 'arm' and n not in ARM_LENGTHS:
                    continue
                cases += [(k, b, i, n) for i in range(len(INPUTS))]
    return cases


def header(cases):
    rows = [f'    {{{k}, {b}, {i}, {n}}},' for k, b, i, n in cases]
    return f'static const mfcc_case_t MFCC_CASES[{len(rows)}] = {{\n' + '\n'.join(rows) + '\n};\n'


def pass_line(cases, image):
    return f'PASS: {len(cases)} MFCC buffer cases ({image})'


def passed(log, returncode, cases, image):
    lines = [line.strip() for line in log.splitlines()]
    return returncode == 0 and 'FAIL:' not in log and pass_line(cases, image) in lines


LENGTH_LINE = re.compile(r'(arm_mfcc_\w+) fftLen (\d+): (\d+) of (\d+) cases; past pTmp up to (\d+) elements touched, '
                         r'(\d+) written')
FIRST_CASE = re.compile(r'FAIL: (arm_mfcc_\w+) fftLen=\d+ bank=\w+ inputs=[\w,]+ (touches \d+ elements past the '
                        r'documented \d+ of pTmp \(\d+ written\)|call \d: the output is not the reference\'s, or is '
                        r'not finite)')


def control_verdict(log, cases, replaced):
    """Why an image's log is not that of the upstream kernels in replaced (type names), or None when it is.

    cases are the image's cases; a replaced kernel the image does not run is ignored."""
    lines = [line.strip() for line in log.splitlines()]
    if any(line.startswith('PASS:') for line in lines):
        return 'the image reported PASS'
    expected, lengths = set(), {}
    for kind in sorted(set(replaced)):
        mine = [c for c in cases if TYPES[c[0]] == kind]
        if not mine:
            continue
        name = f'arm_mfcc_{kind}'
        expected.add(f'FAIL: {name} {len(mine)} of {len(mine)} cases touch memory outside the documented buffers')
        nyquist = [c for c in mine if BANKS[c[1]] == 'nyquist']
        if kind == 'f32':
            expected.add(f'FAIL: {name} {len(nyquist)} of {len(mine)} cases give a wrong output or status')
        for n in LENGTHS:
            count = len([c for c in mine if c[3] == n])
            lengths[(name, n)] = (count, count, n, UPSTREAM_WRITTEN[kind])
    if not expected:
        return 'the image runs none of the replaced kernels'
    summaries = {line for line in lines if line.startswith('FAIL:') and not FIRST_CASE.fullmatch(line)}
    if summaries != expected:
        return f'FAIL summaries are {sorted(summaries)}, expected {sorted(expected)}'
    found = {}
    for line in lines:
        m = LENGTH_LINE.fullmatch(line)
        if m:
            found[(m.group(1), int(m.group(2)))] = tuple(int(g) for g in m.groups()[2:])
    if found != lengths:
        wrong = sorted(k for k in set(found) | set(lengths) if found.get(k) != lengths.get(k))
        return f'the per-length lines differ from the upstream defect for {wrong[:4]}'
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
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='Upstream arm_mfcc_f32.c or arm_mfcc_f16.c replacing the checkout file of the same '
                             'name (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(s).name for s in KERNELS}
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    replaced = [t for t, s in zip(FLOAT_TYPES, KERNELS) if Path(s).name in replacements]
    sources = [replacements.get(Path(s).name, repo / s) for s in KERNELS]
    sources += [repo / s for s in LIBRARY + TEST_DATA]
    sources += [here / 'mve_mfcc_tmp_buffer.c', here / 'corstone300_console.c']
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    failed = False
    for image, cpu in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        kinds = image_types(image, is_clang)
        cases = plan(kinds)
        (build / 'mfcc_tmp_cases.h').write_text(header(cases))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DMFCC_IMAGE="{image}"', f'-DMFCC_EXPECT_HELIUM={int(image == "helium")}',
                  f'-DMFCC_EXPECT_F16={int("f16" in kinds)}']
        if 'f16' not in kinds:
            cflags += ['-DDISABLEFLOAT16']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in [build, repo / 'Include', repo / 'PrivateInclude', repo / 'Testing/Include/Tests',
                        args.cmsis_core / 'Include', device / 'Include']:
            cflags += ['-I' + str(include.resolve())]
        objects = []
        for source in sources:
            if source.stem.endswith('_f16') and 'f16' not in kinds:
                continue
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_mfcc_tmp_buffer.elf'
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log, flush=True)
        # The UART shutdown path returns zero even when the test reports failure.
        if set(replaced) & set(kinds):
            verdict = control_verdict(log, cases, replaced)
            if verdict:
                print(f'negative control did not fail as expected ({image}): {verdict}')
                raise SystemExit(1)
            print(f'negative control failed as expected ({image}) for '
                  + ', '.join(f'arm_mfcc_{t}' for t in replaced if t in kinds))
        elif not passed(log, result.returncode, cases, image):
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
