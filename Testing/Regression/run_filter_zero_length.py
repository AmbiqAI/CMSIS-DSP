#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the zero-length filter regression (filter_zero_length.c) on Corstone-300 (M55).

Biquad cascades with no stage and FIR filters with no tap must return without touching their buffers; the FIR
inits must refuse 0 taps (those that return a status) or write nothing for 0 taps and a block size of 0. Four
images: plain C, the DSP extension with loop unrolling (both without float16), Helium with loop unrolling, and the
auto-vectorized plain C build (ARM_MATH_AUTOVECTORIZE), which runs the plain C float16 kernels. Each prints PASS.
For the negative control, pass upstream files through --source: every case of a replaced file must fail (a fault,
a timeout, a write or the wrong status), and no other case may.
"""
import argparse
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FI = 'Source/FilteringFunctions/'
BLOCKS = (4, 17)
# case name -> (the file that defines its function, its block sizes, float16)
PROCESS = {
    'df1_f32': 'arm_biquad_cascade_df1_f32.c', 'df1_q31': 'arm_biquad_cascade_df1_q31.c',
    'df1_fast_q31': 'arm_biquad_cascade_df1_fast_q31.c', 'df1_q15': 'arm_biquad_cascade_df1_q15.c',
    'df1_fast_q15': 'arm_biquad_cascade_df1_fast_q15.c', 'cas_df1_32x64_q31': 'arm_biquad_cascade_df1_32x64_q31.c',
    'df2T_f32': 'arm_biquad_cascade_df2T_f32.c', 'df2T_f64': 'arm_biquad_cascade_df2T_f64.c',
    'stereo_df2T_f32': 'arm_biquad_cascade_stereo_df2T_f32.c', 'fir_f64': 'arm_fir_f64.c', 'fir_f32': 'arm_fir_f32.c',
    'fir_q31': 'arm_fir_q31.c', 'fir_fast_q31': 'arm_fir_fast_q31.c', 'fir_q7': 'arm_fir_q7.c',
}
PROCESS_F16 = {'df1_f16': 'arm_biquad_cascade_df1_f16.c', 'df2T_f16': 'arm_biquad_cascade_df2T_f16.c',
               'stereo_df2T_f16': 'arm_biquad_cascade_stereo_df2T_f16.c', 'fir_f16': 'arm_fir_f16.c'}
VOID_INITS = ('f64', 'f32', 'q31', 'q7')
STATUS_INITS = ['fir_init_q15'] + [f'fir_decimate_init_{t}' for t in ('f64', 'f32', 'q31', 'q15')] + \
               [f'fir_interpolate_init_{t}' for t in ('f32', 'q31', 'q15')]
# Library files each image builds besides the kernels above.
INITS = [f'arm_biquad_cascade_{k}_init_{t}.c' for k, t in
         (('df1', 'f32'), ('df1', 'q31'), ('df1', 'q15'), ('df1_32x64', 'q31'), ('df2T', 'f32'), ('df2T', 'f64'),
          ('stereo_df2T', 'f32'))] + [f'arm_fir_init_{t}.c' for t in ('f64', 'f32', 'q31', 'q7', 'q15')] + \
        [f'arm_fir_decimate_init_{t}.c' for t in ('f64', 'f32', 'q31', 'q15')] + \
        [f'arm_fir_interpolate_init_{t}.c' for t in ('f32', 'q31', 'q15')]
INITS_F16 = ['arm_biquad_cascade_df1_init_f16.c', 'arm_biquad_cascade_df2T_init_f16.c',
             'arm_biquad_cascade_stereo_df2T_init_f16.c', 'arm_fir_init_f16.c']
# image, cpu, defines, float16
BUILDS = (('plain_c', 'cortex-m55+nomve+nodsp', ['-DDISABLEFLOAT16'], False),
          ('dsp_unroll', 'cortex-m55+nomve', ['-DARM_MATH_LOOPUNROLL', '-DDISABLEFLOAT16'], False),
          ('helium_unroll', 'cortex-m55', ['-DARM_MATH_LOOPUNROLL'], True),
          ('autovec', 'cortex-m55', ['-DARM_MATH_LOOPUNROLL', '-DARM_MATH_AUTOVECTORIZE'], True))


def file_of(name):
    """The source file that defines the function of a case."""
    return PROCESS.get(name) or PROCESS_F16.get(name) or f'arm_{name}.c'


def cases(f16):
    """The case names of an image, in the order it runs them, as 'name blockSize=n'."""
    names = [f'{n} blockSize={b}' for n in list(PROCESS) + (list(PROCESS_F16) if f16 else []) for b in BLOCKS]
    names += [f'fir_init_{t} blockSize=0' for t in VOID_INITS + (('f16',) if f16 else ())]
    names += [f'{n} blockSize=4' for n in STATUS_INITS]
    return names


def kernels(f16):
    return sorted(set(PROCESS.values()) | (set(PROCESS_F16.values()) if f16 else set()))


def expected(image, f16, replaced):
    """The result lines, reasons left out, of an image whose files in replaced are the upstream ones."""
    fails = [f'FAIL: {c}' for c in cases(f16) if file_of(c.split()[0]) in replaced]
    if fails:
        return fails + [f'FAIL: {len(fails)} zero-length filter cases ({image})']
    return [f'PASS: {len(cases(f16))} zero-length filter cases ({image})']


def verdict(image, f16, log, returncode, replaced=()):
    lines = []
    for line in log.splitlines():
        line = line.strip()
        if line.startswith('FAIL:') and line.endswith(')') and ' blockSize=' in line:
            line = line[:line.rindex(' (')]
        if line.startswith(('PASS:', 'FAIL:')):
            lines.append(line)
    return returncode == 0 and lines == expected(image, f16, set(replaced))


def main(argv=None):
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
                        help='Upstream file replacing the checkout file of the same name (negative control)')
    args = parser.parse_args(argv)
    known = set(kernels(True)) | set(INITS) | set(INITS_F16)
    replacements = {s.name: s.resolve() for s in args.source}
    if (len(replacements) != len(args.source) or set(replacements) - known
            or not all(s.is_file() for s in replacements.values())):
        parser.error('--source must name existing kernel or init files of this regression, each once')
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    env = os.environ.copy()
    if args.fvp_root:
        root = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(root / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        fvp = root / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        fvp = args.fvp.resolve()
    linker_script = args.platform_linker.resolve()
    failed = False
    for image, cpu, defines, f16 in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        target = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', '-DARMCM55',
                  *(f'-I{d.resolve()}' for d in (args.cmsis_core / 'Include', device / 'Include'))]
        cflags = [*target, f'-{args.opt}', '-ffast-math', '-flax-vector-conversions', '-ffunction-sections',
                  '-fdata-sections', *defines, f'-DZERO_IMAGE="{image}"', f'-I{REPO / "Include"}',
                  f'-I{REPO / "PrivateInclude"}']
        if 'clang' in Path(args.compiler).name:
            cflags.insert(0, '--target=arm-none-eabihf')
        files = kernels(f16) + INITS + (INITS_F16 if f16 else [])
        sources = [replacements.get(f, REPO / FI / f) for f in files]
        sources += [here / 'filter_zero_length.c', here / 'corstone300_console.c']
        objects = []
        for source in sources:
            objects.append(str(build / (source.stem + '.o')))
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', objects[-1]], check=True)
        elf = build / 'filter_zero_length.elf'
        subprocess.run([args.linker, *target, *objects, str(device / 'Source/startup_ARMCM55.c'),
                        str(device / 'Source/system_ARMCM55.c'), f'-L{linker_script.parent}', f'-T{linker_script}',
                        '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
        cmd = [str(fvp), '-a', str(elf)]
        for setting in ['mps3_board.visualisation.disable-visualisation=1',
                        'mps3_board.uart0.out_file=-', 'mps3_board.uart0.unbuffered_output=1',
                        'mps3_board.uart0.shutdown_on_eot=1', 'mps3_board.uart0.shutdown_tag=EXITTHESIM']:
            cmd += ['-C', setting]
        for port in [0, 1, 2, 5]:
            cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        ok = verdict(image, f16, log, result.returncode, set(replacements))
        if replacements:
            print(f'negative control ({image}) ' + ('failed as expected' if ok else 'did not fail as expected'))
        failed |= not ok
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
