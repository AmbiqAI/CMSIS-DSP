#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the special-input regression of arm_jensenshannon_distance_f16 and arm_jensenshannon_distance_f32 on
Corstone-300 (M55).

The Helium loops take t = (pA + pB) / 2, multiply each input by vrecip_medprec(t) and take vlogq of the quotient.
Helium flushes float32 subnormals, the reciprocal is subnormal from t = 2^126 (2^14 in float16) and reads a float16
subnormal as a normal, so a subnormal or a large probability made a quotient zero, its logarithm -inf, and the sum
-inf or NaN, for which arm_sqrt returns 0: the kernels returned 0 where the plain C path returns the distance.

The image (mve_jensenshannon_special.c) holds each kernel and, built from the same source with
ARM_MATH_AUTOVECTORIZE, its plain C path as the reference. Each call puts a pair of PAIRS into an ordinary
probability vector, at every position of every size of SIZES up to ALL_POSITIONS and at LONG_POSITIONS of longer
ones; PLAIN_SIZES are calls without a pair. A call with an exact pair must return the reference's bits; any other
call takes the Helium loop and must return, in float32, a result within BOUND of the reference, in float16 a
finite one. The hash of the reference bits of the exact calls must agree between the images.

Two images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve, the kernels' plain C
paths; the float16 kernel and reference as the test framework's variant F builds them); each must pass. The
regression compiles with the given compiler (Arm GNU or an ATfE clang) and the library's -ffast-math, and links
with an Arm GNU toolchain.

Negative control: pass the upstream arm_jensenshannon_distance_f16.c and _f32.c through --source. The Helium image
must then report each replaced kernel failing on CONTROL_FAILURES exact calls, so many of them returning 0, and on no
ordinary call, with no other FAIL line and no PASS line; the scalar image must pass (image_verdict). The float32
kernel returned 0 at every exact call it failed; the float16 one fails the others by its loop's precision.
"""
import argparse
import os
import random
import re
import struct
import subprocess
from pathlib import Path

DI = 'DistanceFunctions/'
KERNELS = {'f16': 'arm_jensenshannon_distance_f16.c', 'f32': 'arm_jensenshannon_distance_f32.c'}
FUNCTIONS = {'f16': 'arm_jensenshannon_distance_f16', 'f32': 'arm_jensenshannon_distance_f32'}
TYPES = ('f16', 'f32')
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
PACK = {'f16': ('<e', '<H'), 'f32': ('<f', '<I')}
DIGITS = {'f16': 4, 'f32': 8}
MAX_N = 33
BASE_ROWS = 4
SIZES = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33]
ALL_POSITIONS = 17
LONG_POSITIONS = [0, 15, 16, 31, 32]
PLAIN_SIZES = list(range(0, 18)) + [33]
# |result - reference| <= abs + rel * |reference| for a float32 call through the Helium loop: the absolute bound of
# Arm's DistanceTestsF32 for this kernel, and a relative term for the large probabilities near 2^126.
BOUND = {'abs': 1.0e-3, 'rel': 1.0e-4}
# (pA, pB, exact). Exact pairs are outside what the Helium loop computes: the call must return the plain C bits.
PAIRS = {
    'f32': [(0x00000001, 0x3F000000, 1),  # smallest subnormal pA
            (0x007FFFFF, 0x3F000000, 1),  # largest subnormal pA
            (0x3F000000, 0x00000001, 1),  # smallest subnormal pB
            (0x3E800000, 0x002AAAAA, 1),  # subnormal pB
            (0x00000010, 0x00000001, 1),  # both subnormal
            (0x00800000, 0x7E000000, 1),  # smallest normal against 2^125: the quotient underflows
            (0x7F000000, 0x3F000000, 1),  # 2^127
            (0x7EFFFFFF, 0x7E800000, 1),  # near FLT_MAX / 2, t above 2^126
            (0x7EC00000, 0x7E000000, 1),  # t = 2^126
            (0x7F7FFFFF, 0x3F000000, 1),  # FLT_MAX
            (0x00000000, 0x3F000000, 1),  # zero pA
            (0x3F000000, 0x00000000, 1),  # zero pB
            (0x00000000, 0x00000000, 1),  # both zero
            (0x7F800000, 0x3F000000, 1),  # +inf
            (0xBE800000, 0x3F000000, 1),  # negative
            (0x7FC00000, 0x3F000000, 1),  # NaN
            (0x7EBFFFFF, 0x7E000000, 1),  # t just below 2^126: the reciprocal's estimate leaves the normals
            (0x7E000000, 0x7E800000, 0),  # t = 1.5 * 2^125: large probabilities the loop computes
            (0x3E800000, 0x3F400000, 0)],  # ordinary
    'f16': [(0x0001, 0x3C00, 1),  # smallest subnormal pA against 1: the quotient is subnormal
            (0x3C00, 0x0001, 1),  # smallest subnormal pB
            (0x03FF, 0x7000, 1),  # largest subnormal pA against 8192
            (0x0001, 0x0001, 1),  # both subnormal: t is subnormal
            (0x0400, 0x7000, 1),  # smallest normal against 8192: the quotient is subnormal
            (0x7800, 0x3800, 1),  # 32768
            (0x7BFF, 0x3800, 1),  # F16_MAX
            (0x7600, 0x7000, 1),  # t = 2^14
            (0x0000, 0x3800, 1),  # zero pA
            (0x3800, 0x0000, 1),  # zero pB
            (0x0000, 0x0000, 1),  # both zero
            (0x7C00, 0x3800, 1),  # +inf
            (0xB400, 0x3800, 1),  # negative
            (0x7E00, 0x3800, 1),  # NaN
            (0x75FF, 0x7000, 0),  # t just below 2^14
            (0x3400, 0x3A00, 0)],  # ordinary
}
NONE = 0xFF
# (exact calls failed, of which returned 0) by the upstream Helium kernels, the same with Arm GNU 14.3.1 and ATfE
# 20.1.0 at -O2 and -O3.
CONTROL_FAILURES = {'f16': (551, 183), 'f32': (920, 920)}
FAIL_SUMMARY = re.compile(r'FAIL: (\S+) (\d+) of \d+ exact calls \((\d+) returned 0\), (\d+) of \d+ ordinary calls')
HASH = re.compile(r'INFO: (\S+) exact reference hash (0x[0-9A-F]{8})')


def to_bits(kind, value):
    code, word = PACK[kind]
    return struct.unpack(word, struct.pack(code, value))[0]


def base_rows(kind):
    """BASE_ROWS rows of MAX_N ordinary probabilities in [0.05, 1) for each input, as bits."""
    rng = random.Random(0x4A53 + (16 if kind == 'f16' else 32))
    return [([to_bits(kind, rng.uniform(0.05, 1.0)) for _ in range(MAX_N)],
             [to_bits(kind, rng.uniform(0.05, 1.0)) for _ in range(MAX_N)]) for _ in range(BASE_ROWS)]


def call_count(kind):
    per_pair = sum(n if n <= ALL_POSITIONS else len(LONG_POSITIONS) for n in SIZES)
    return len(PLAIN_SIZES) + per_pair * len(PAIRS[kind])


def pass_line(image):
    return f'PASS: {sum(call_count(kind) for kind in TYPES)} Jensen-Shannon calls ({image})'


def hex_rows(values, digits, per_line):
    return ',\n'.join('    ' + ', '.join(f'0x{v:0{digits}X}U' for v in values[i:i + per_line])
                      for i in range(0, len(values), per_line))


def header():
    if any(len(PAIRS[kind]) >= NONE for kind in TYPES) or max(SIZES + PLAIN_SIZES) > MAX_N:
        raise ValueError('a pair index does not fit a byte or a size exceeds MAX_N')
    text = ['/* Generated by run_mve_jensenshannon_special.py. */', '#include <stdint.h>',
            f'#define JSS_MAX_N {MAX_N}U', f'#define JSS_BASE_ROWS {BASE_ROWS}U', f'#define JSS_NONE {NONE}U',
            f'#define JSS_ALL_POSITIONS {ALL_POSITIONS}U', f'#define JSS_LONG_POSITION_COUNT {len(LONG_POSITIONS)}U',
            f'#define JSS_F32_BOUND_ABS {BOUND["abs"]!r}', f'#define JSS_F32_BOUND_REL {BOUND["rel"]!r}',
            'static const uint32_t JSS_SIZES[] = {' + ', '.join(f'{n}U' for n in SIZES) + '};',
            'static const uint32_t JSS_PLAIN_SIZES[] = {' + ', '.join(f'{n}U' for n in PLAIN_SIZES) + '};',
            'static const uint32_t JSS_LONG_POSITIONS[] = {' + ', '.join(f'{n}U' for n in LONG_POSITIONS) + '};']
    for kind in TYPES:
        tag, digits = kind.upper(), DIGITS[kind]
        word = 'uint16_t' if kind == 'f16' else 'uint32_t'
        rows = base_rows(kind)
        for name, column in (('A', 0), ('B', 1)):
            body = ',\n'.join('    {\n' + hex_rows(row[column], digits, 8).replace('    ', '        ') + '\n    }'
                              for row in rows)
            text.append(f'static const {word} JSS_{tag}_BASE_{name}[{BASE_ROWS}][JSS_MAX_N] = {{\n{body}\n}};')
        pairs = PAIRS[kind]
        text.append(f'#define JSS_{tag}_PAIR_COUNT {len(pairs)}U')
        text.append(f'static const {word} JSS_{tag}_PAIRS[{len(pairs)}][2] = {{\n'
                    + ',\n'.join(f'    {{0x{a:0{digits}X}U, 0x{b:0{digits}X}U}}' for a, b, _ in pairs) + '\n};')
        text.append(f'static const uint8_t JSS_{tag}_EXACT[{len(pairs)}] = {{'
                    + ', '.join(f'{e}U' for _, _, e in pairs) + '};')
    return '\n'.join(text) + '\n'


def scalar_kernel_flags(cflags):
    """The scalar image's flags for the float16 kernel and reference: the plain C path as the test framework's
    variant F builds it. Under -mcpu=cortex-m55+nomve Arm GNU 14.3.1 loads a float16 with the Advanced SIMD VLD1,
    which is undefined on the M55."""
    return ['-mcpu=cortex-m55' if f.startswith('-mcpu=') else f for f in cflags] + ['-DARM_MATH_AUTOVECTORIZE']


def hashes(log):
    return dict(m.groups() for m in (HASH.fullmatch(x.strip()) for x in log.splitlines()) if m)


def image_verdict(image, log, replaced, expected_pass):
    """None when an image behaved as required, else the reason it did not. replaced: the types whose upstream
    kernels the image holds (a negative control when not empty)."""
    lines = [line.strip() for line in log.splitlines()]
    fails = [x for x in lines if x.startswith('FAIL:')]
    passes = [x for x in lines if x.startswith('PASS:')]
    if sorted(hashes(log)) != sorted(FUNCTIONS.values()):
        return 'no reference hash for each kernel'
    if not replaced or image != 'helium':
        return None if passes == [expected_pass] and not fails else 'did not pass'
    if passes:
        return 'reported PASS'
    matches = [FAIL_SUMMARY.fullmatch(x) for x in fails]
    other = [x for x, m in zip(fails, matches) if m is None]
    if other:
        return f'unexpected FAIL lines: {other}'
    named = sorted(m.group(1) for m in matches)
    wanted = sorted(FUNCTIONS[kind] for kind in replaced)
    if named != wanted:
        return f'failures reported for {", ".join(named) or "nothing"}, expected {", ".join(wanted)}'
    counts = {m.group(1): (int(m.group(2)), int(m.group(3))) for m in matches}
    if any(counts[FUNCTIONS[kind]] != CONTROL_FAILURES[kind] for kind in replaced):
        return f'exact calls failed and returned 0: {counts}, expected {CONTROL_FAILURES}'
    if any(int(m.group(4)) != 0 for m in matches):
        return 'a kernel failed an ordinary call'
    return None


def run_verdict(logs, replaced):
    """The problems of a run: logs maps each image to its log."""
    problems = [f'{image}: {reason}' for image, log in logs.items()
                if (reason := image_verdict(image, log, replaced, pass_line(image)))]
    found = [hashes(log) for log in logs.values()]
    if not problems and any(h != found[0] for h in found):
        problems.append('the images disagree on the reference of the exact calls')
    return problems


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
                        help=f'Upstream kernel replacing the checkout file, one of {", ".join(KERNELS.values())} '
                             '(negative control; repeatable)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - set(KERNELS.values())
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'replacement files not found: {missing}')
    replaced = [kind for kind in TYPES if KERNELS[kind] in replacements]
    sources = {kind: replacements.get(KERNELS[kind], repo / 'Source' / DI / KERNELS[kind]) for kind in TYPES}
    build_root = args.build_dir.resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    (build_root / 'jensenshannon_cases.h').write_text(header())
    includes = [build_root, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                device / 'Include']
    test = here / 'mve_jensenshannon_special.c'
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    logs = {}
    for image, cpu in BUILDS:
        build = build_root / image
        build.mkdir(exist_ok=True)
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        cflags += ['-I' + str(Path(i).resolve()) for i in includes]
        f16_flags = cflags if image == 'helium' else scalar_kernel_flags(cflags)
        f16_reference = scalar_kernel_flags(cflags)
        reference = '-DARM_MATH_AUTOVECTORIZE'
        # (source, object, flags): the kernels, their plain C paths under other names, the float16 table of the
        # Helium logarithm, the test (without -ffast-math, which could fold its checks), the test a second time
        # as the caller of the float16 functions, and the console.
        units = [(sources['f16'], build / 'kernel_f16.o', f16_flags),
                 (sources['f32'], build / 'kernel_f32.o', cflags),
                 (sources['f16'], build / 'reference_f16.o',
                  f16_reference + ['-Darm_jensenshannon_distance_f16=jss_reference_f16_raw']),
                 (sources['f32'], build / 'reference_f32.o',
                  cflags + [reference, '-Darm_jensenshannon_distance_f32=jss_reference_f32']),
                 (repo / 'Source/CommonTables/arm_common_tables_f16.c', build / 'arm_common_tables_f16.o', cflags),
                 (repo / 'Source/CommonTables/arm_common_tables.c', build / 'arm_common_tables.o', cflags),
                 (test, build / 'mve_jensenshannon_special.o', cflags + ['-fno-fast-math']),
                 (test, build / 'f16_caller.o', f16_flags + ['-DJSS_F16_CALLER']),
                 (here / 'corstone300_console.c', build / 'corstone300_console.o', cflags)]
        for source, obj, flags in units:
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
        elf = build / 'mve_jensenshannon_special.elf'
        subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *[str(o) for _, o, _ in units],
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
        completed = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        log = completed.stdout + completed.stderr
        (build / 'run.log').write_text(log)
        print(f'== {image} ({cpu})\n{log}')
        # The UART shutdown path returns zero even when the test reports failure.
        logs[image] = log if completed.returncode == 0 else log + '\nFAIL: the model exited with an error'
    problems = run_verdict(logs, replaced)
    if replaced:
        if problems:
            print('negative control did not fail as expected; ' + '; '.join(problems))
            return 1
        print('negative control failed as expected: helium '
              + ', '.join(FUNCTIONS[kind] for kind in replaced) + '; scalar passes')
        return 0
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
