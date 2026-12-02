#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the CFFT Q15 alignment regression on Corstone-300 (M55).

arm_cfft_q15 documents no alignment requirement beyond the q15 element, but
the upstream Helium kernel loads complex pairs with 32-bit gathers and
scatters, which take an UNALIGNED UsageFault on a buffer at 2 mod 4. The
image (mve_cfft_q15_unaligned.c) runs every length 16..4096, both directions
and both bitReverseFlag values on a word-aligned buffer and on the same data
at offset 2, and requires bit-identical outputs; it checks the natural-order
outputs against a double-precision FFT and prints an FNV-1a hash of every
aligned output, so logs of different kernels or compilers can be compared
for aligned bit-identity. Two images are built: Helium (-mcpu=cortex-m55)
and the DSP-extension path (-mcpu=cortex-m55+nomve).

The regression compiles with the given compiler (Arm GNU or ATfE clang) and
links with an Arm GNU toolchain, so that one runner serves both compiler
families. For the negative control, pass the upstream arm_cfft_q15.c through
--source and the upstream arm_vec_fft.h through --vec-fft-header; only the
Helium image is then built, and the run succeeds only if the image reports
exactly one recovered UNALIGNED UsageFault (UFSR 0x0100) for every unaligned
call the overridden code faults on, and nothing else, and fails: all 36 with
--source, the 18 bitReverseFlag 1 calls with --vec-fft-header alone (only the
bit reversal is then the faulting code). With --source, a guard fault at
offset 0 is also accepted, at most one per configuration: the upstream kernel
reads past the end of every aligned buffer, a defect this fork fixed
separately. The image's fault count must equal the faults it printed.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

LENGTHS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
CALLS = len(LENGTHS) * 2 * 2 * 2  # directions * bitReverseFlag * alignment
# (image name, -mcpu, path name printed by the image)
BUILDS = (('helium', 'cortex-m55', 'helium'),
          ('dsp', 'cortex-m55+nomve', 'dsp'))
FAULT_LINE = (r'FAULT: CFFT Q15 (forward|inverse) len \d+ brev [01] offset 2 '
              r'(UFSR 0x[0-9a-f]{4}|guard MMFAR 0x[0-9a-f]{8}) PC 0x[0-9a-f]{8}')
ANY_FAULT = re.compile(r'FAULT: CFFT Q15 (forward|inverse) len (\d+) brev ([01]) offset ([02]) '
                       r'(?:UFSR 0x(?P<ufsr>[0-9a-f]{4})|(?P<guard>guard) MMFAR 0x[0-9a-f]{8}) PC 0x[0-9a-f]{8}')
UNALIGNED_UFSR = '0100'


def expected_unaligned(source_override):
    """(direction, length, bitReverseFlag) of every unaligned call the overridden code faults on."""
    return {(d, n, b) for d in ('forward', 'inverse') for n in LENGTHS for b in (0, 1)
            if source_override or b == 1}


def control_verdict(lines, source_override):
    """None if the log shows exactly the expected negative-control faults, else the reason."""
    unaligned, aligned = set(), set()
    for line in lines:
        if not line.startswith('FAULT:'):
            continue
        m = ANY_FAULT.fullmatch(line)
        if not m or int(m.group(2)) not in LENGTHS:
            return f'unexpected fault line: {line}'
        key = (m.group(1), int(m.group(2)), int(m.group(3)))
        if m.group(4) == '2':
            if m.group('ufsr') != UNALIGNED_UFSR:
                return f'an unaligned call faulted other than with UNALIGNED: {line}'
            if key in unaligned:
                return f'duplicate fault: {line}'
            unaligned.add(key)
        else:
            if not source_override or not m.group('guard'):
                return f'unexpected fault on an aligned buffer: {line}'
            if key in aligned:
                return f'duplicate fault: {line}'
            aligned.add(key)
    expected = expected_unaligned(source_override)
    if unaligned != expected:
        return (f'{len(expected - unaligned)} expected UNALIGNED faults missing, '
                f'{len(unaligned - expected)} unexpected')
    count = len(unaligned) + len(aligned)
    if any(line.startswith('PASS:') for line in lines):
        return 'the image reported PASS'
    fails = [line for line in lines if line.startswith('FAIL:')]
    if fails != [f'FAIL: {count} of {CALLS} CFFT Q15 calls faulted (helium)']:
        return f'the FAIL lines do not state the {count} faults printed: {fails}'
    return None


def main(argv=None):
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
    parser.add_argument('--linker',
                        help='Arm GNU driver used to link (default: --compiler, or arm-none-eabi-gcc for clang)')
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path,
                        help='Upstream arm_cfft_q15.c replacing the checkout file (negative control)')
    parser.add_argument('--vec-fft-header', type=Path,
                        help='Upstream arm_vec_fft.h shadowing PrivateInclude (negative control)')
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    kernel = repo / 'Source/TransformFunctions/arm_cfft_q15.c'
    if args.source:
        if args.source.name != kernel.name:
            parser.error(f'--source must be a {kernel.name}')
        if not args.source.is_file():
            parser.error(f'--source file not found: {args.source}')
        kernel = args.source.resolve()
    if args.vec_fft_header and args.vec_fft_header.name != 'arm_vec_fft.h':
        parser.error('--vec-fft-header must be a copy of arm_vec_fft.h')
    control = bool(args.source or args.vec_fft_header)
    is_clang = 'clang' in Path(args.compiler).name
    linker = args.linker or ('arm-none-eabi-gcc' if is_clang else args.compiler)
    sources = [here / 'mve_cfft_q15_unaligned.c', here / 'corstone300_console.c', kernel]
    sources += [repo / 'Source' / f for f in (
        'TransformFunctions/arm_cfft_init_q15.c', 'TransformFunctions/arm_cfft_radix4_q15.c',
        'TransformFunctions/arm_bitreversal2.c', 'CommonTables/arm_common_tables.c',
        'CommonTables/arm_const_structs.c', 'CommonTables/arm_mve_tables.c')]
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    # The faulty path is the Helium one, so a negative control builds only that image.
    builds = BUILDS[:1] if control else BUILDS
    for image, cpu, path_name in builds:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        includes = []
        if args.vec_fft_header:
            (build / 'override').mkdir(exist_ok=True)
            shutil.copyfile(args.vec_fft_header, build / 'override/arm_vec_fft.h')
            includes.append(build / 'override')
        includes += [repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include']
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  '-DDISABLEFLOAT16']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in includes:
            cflags += ['-I' + str(include.resolve())]
        objects = []
        for source in sources:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_cfft_q15_unaligned.elf'
        subprocess.run([linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *objects,
                        str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                        '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                        '-I' + str(device / 'Include'),
                        '-L' + str(args.platform_linker.resolve().parent),
                        '-T' + str(args.platform_linker.resolve()),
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
        lines = [line.strip() for line in log.splitlines()]
        # The UART shutdown path returns zero even when the test reports failure.
        if control:
            reason = control_verdict(lines, bool(args.source))
            if reason:
                print(f'negative control did not fail as expected: {reason}')
                raise SystemExit(1)
            print(f'negative control failed as expected '
                  f'({len(expected_unaligned(bool(args.source)))} recovered unaligned faults)')
        elif (result.returncode or 'FAIL:' in log or 'FAULT:' in log
              or f'PASS: {CALLS} CFFT Q15 alignment calls ({path_name})' not in lines):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
