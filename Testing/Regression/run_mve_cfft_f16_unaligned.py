#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the CFFT F16 alignment regression on Corstone-300 (M55).

arm_cfft_f16 documents no alignment requirement beyond the float16 element,
but the upstream Helium kernel loads and stores the complex pairs of its last
radix-4 stage with 32-bit gathers and scatters, which take an UNALIGNED
UsageFault on a buffer at 2 mod 4. The image (mve_cfft_f16_unaligned.c) runs
every length 16..4096, both directions and both bitReverseFlag values on a
word-aligned buffer and on the same data at offset 2, and requires
bit-identical outputs; it checks the natural-order outputs against a
double-precision FFT and prints an FNV-1a hash of every aligned output, so
logs of different kernels or compilers can be compared for aligned
bit-identity. Only the Helium image is built: the fault is in the Helium
kernel, and the scalar float16 kernel cannot run in an Arm GNU
-mcpu=cortex-m55+nomve image (it loads __fp16 with an Advanced SIMD VLD1).

The regression compiles with the given compiler (Arm GNU or ATfE clang) and
links with an Arm GNU toolchain, so that one runner serves both compiler
families. For the negative control, pass the upstream arm_cfft_f16.c (or the
kernel before this fix) through --source; the run then succeeds only if the
image reports exactly one recovered UNALIGNED UsageFault (UFSR 0x0100) for
every unaligned call, 36 in all, at most one guard fault per configuration
on the aligned buffer (the upstream kernel reads past the end of every
aligned buffer, a defect this fork fixed separately), nothing else, and a
FAIL line whose count equals the faults it printed.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess

LENGTHS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
CALLS = len(LENGTHS) * 2 * 2 * 2  # directions * bitReverseFlag * alignment
PASS = f'PASS: {CALLS} CFFT F16 alignment calls (helium)'
ANY_FAULT = re.compile(r'FAULT: CFFT F16 (forward|inverse) len (\d+) brev ([01]) offset ([02]) '
                       r'(?:UFSR 0x(?P<ufsr>[0-9a-f]{4})|(?P<guard>guard) MMFAR 0x[0-9a-f]{8}) PC 0x[0-9a-f]{8}')
UNALIGNED_UFSR = '0100'
EXPECTED_UNALIGNED = {(d, n, b) for d in ('forward', 'inverse') for n in LENGTHS for b in (0, 1)}


def control_verdict(lines):
    """None if the log shows exactly the expected negative-control faults, else the reason."""
    unaligned, aligned = set(), set()
    for line in lines:
        if not line.startswith('FAULT:'):
            continue
        m = ANY_FAULT.fullmatch(line)
        if not m or int(m.group(2)) not in LENGTHS:
            return f'unexpected fault line: {line}'
        key = (m.group(1), int(m.group(2)), int(m.group(3)))
        seen = unaligned if m.group(4) == '2' else aligned
        if m.group(4) == '2' and m.group('ufsr') != UNALIGNED_UFSR:
            return f'an unaligned call faulted other than with UNALIGNED: {line}'
        if m.group(4) == '0' and not m.group('guard'):
            return f'an aligned call faulted other than in the guard: {line}'
        if key in seen:
            return f'duplicate fault: {line}'
        seen.add(key)
    if unaligned != EXPECTED_UNALIGNED:
        return (f'{len(EXPECTED_UNALIGNED - unaligned)} expected UNALIGNED faults missing, '
                f'{len(unaligned - EXPECTED_UNALIGNED)} unexpected')
    if any(line.startswith('PASS:') for line in lines):
        return 'the image reported PASS'
    count = len(unaligned) + len(aligned)
    fails = [line for line in lines if line.startswith('FAIL:')]
    if fails != [f'FAIL: {count} of {CALLS} CFFT F16 calls faulted (helium)']:
        return f'the FAIL lines do not state the {count} faults printed: {fails}'
    return None


def pass_verdict(log, returncode):
    lines = [line.strip() for line in log.splitlines()]
    return (returncode == 0 and 'FAIL:' not in log and 'FAULT:' not in log
            and lines.count(PASS) == 1)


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
                        help='Upstream arm_cfft_f16.c replacing the checkout file (negative control)')
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    kernel = repo / 'Source/TransformFunctions/arm_cfft_f16.c'
    if args.source:
        if args.source.name != kernel.name:
            parser.error(f'--source must be a {kernel.name}')
        if not args.source.is_file():
            parser.error(f'--source file not found: {args.source}')
        kernel = args.source.resolve()
    is_clang = 'clang' in Path(args.compiler).name
    linker = args.linker or ('arm-none-eabi-gcc' if is_clang else args.compiler)
    sources = [here / 'mve_cfft_f16_unaligned.c', here / 'corstone300_console.c', kernel]
    sources += [repo / 'Source' / f for f in (
        'TransformFunctions/arm_cfft_init_f16.c', 'CommonTables/arm_common_tables_f16.c',
        'CommonTables/arm_const_structs_f16.c', 'CommonTables/arm_mve_tables_f16.c',
        'CommonTables/arm_common_tables.c', 'CommonTables/arm_mve_tables.c')]
    build = args.build_dir.resolve() / 'helium'
    build.mkdir(parents=True, exist_ok=True)
    cflags = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
              '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
    if is_clang:
        cflags = ['--target=arm-none-eabihf'] + cflags
    for include in (repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include'):
        cflags += ['-I' + str(include.resolve())]
    objects = []
    for source in sources:
        obj = build / (source.stem + '.o')
        subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
        objects.append(str(obj))
    elf = build / 'mve_cfft_f16_unaligned.elf'
    subprocess.run([linker, '-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', *objects,
                    str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                    '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                    '-I' + str(device / 'Include'),
                    '-L' + str(args.platform_linker.resolve().parent),
                    '-T' + str(args.platform_linker.resolve()),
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
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    log = result.stdout + result.stderr
    (build / 'run.log').write_text(log)
    print(log)
    # The UART shutdown path returns zero even when the test reports failure.
    if args.source:
        reason = control_verdict([line.strip() for line in log.splitlines()])
        if reason:
            print(f'negative control did not fail as expected: {reason}')
            return 1
        print(f'negative control failed as expected ({len(EXPECTED_UNALIGNED)} recovered unaligned faults)')
        return 0
    return 0 if pass_verdict(log, result.returncode) else 1


if __name__ == '__main__':
    raise SystemExit(main())
