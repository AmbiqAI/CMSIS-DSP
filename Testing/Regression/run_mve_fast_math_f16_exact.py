#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the float16 FastMath regression (arm_vlog_f16, arm_vexp_f16, the Helium vlogq_f16, vexpq_f16 and
vtanhq_f16 of arm_vec_math_f16.h, and the tanh of arm_svm_sigmoid_predict_f16) on Corstone-300 (M55).

Every float16 bit pattern goes through each kernel and is compared with the target's logf/expf, rounded to
float16 as the plain C paths round: an infinite reference needs the same infinity, a NaN reference a NaN, a
finite one a finite result. BOUND, the bound of Arm's FastMathF16 suite, is applied to a finite result where the
arithmetic meets it (see bounded() in mve_fast_math_f16_exact.c); the other finite results outside it are
counted and may not exceed OUTSIDE_LIMIT. The image also checks the class of each target reference against the model here (log_reference,
exp_reference), which the framework suite FastMathClassF16 takes its references from.

vtanhq_f16 takes every bit pattern too, against the target's tanhf: a NaN for a NaN, else a finite result with
the sign of the reference, equal to it where it is +-1 (from TANH_ONE up) and within TANH_BOUND elsewhere.
arm_svm_sigmoid_predict_f16 (vtanhq_f16 with Helium, tanhf in plain C) is held to the same through its class,
for every input but the NaN.

Two images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve, the kernels' plain C
paths); each must pass. The regression compiles with the given compiler (Arm GNU or an ATfE clang) and the
library's -ffast-math, and links with an Arm GNU toolchain.

Negative control: pass an unmodified upstream arm_vlog_f16.c through --source and the upstream arm_vec_math_f16.h
through --vec-math-header (put ahead of Include/). The Helium image must then report a failure for each of
arm_vlog_f16, arm_vexp_f16, vlogq_f16, vtanhq_f16 and arm_svm_sigmoid_predict_f16, and the scalar image for
arm_vlog_f16, with no other FAIL line and no PASS line (control_verdict).
"""
import argparse
import math
import os
import random
import re
import shutil
import struct
import subprocess
from pathlib import Path

FM = 'FastMathFunctions/'
KERNELS = ['arm_vlog_f16.c', 'arm_vexp_f16.c']
SIGMOID = 'SVMFunctions/arm_svm_sigmoid_predict_f16.c'
HEADER = 'arm_vec_math_f16.h'
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
# FastMathF16.cpp: ABS_ERROR and REL_ERROR of test_vlog_f16 and test_vexp_f16, |ref - val| <= abs + rel * |ref|.
BOUND = {'abs': 1.0e-3, 'rel': 1.0e-3}
# vtanhq_f16: the absolute term of BOUND, and a relative term for the float16 arithmetic as it is (up to 3.9 %
# from tanh below TANH_ONE); no tolerance where the reference is +-1.
TANH_BOUND = {'abs': 1.0e-3, 'rel': 4.0e-2}
FINITE, PLUS_INF, MINUS_INF, NAN = 0, 1, 2, 3
QNAN, F16_PLUS_INF, F16_MINUS_INF = 0x7E00, 0x7C00, 0xFC00
VLOG, VEXP = 0, 1
FUNCTIONS = ('arm_vlog_f16', 'arm_vexp_f16')
LANES = 8
SIZES = list(range(0, 10)) + [15, 16, 17, 23, 255]
# Finite sweep results outside BOUND on the inputs that are not held to it (bounded() in the image), per image
# and in the order arm_vlog_f16, arm_vexp_f16, vlogq_f16: the counts of arithmetic the special-input fix leaves
# as it was, the same with Arm GNU 14.3.1 and ATfE 20.1.0 at -O2 and -O3. More than that fails.
OUTSIDE_LIMIT = {'helium': (0, 1589, 14359), 'scalar': (11, 0, 0)}
FAIL_SUMMARY = re.compile(r'FAIL: (\S+) \d+ of \d+ cases \(\d+ elements\), \d+ of 65536 sweep inputs')
# What an upstream file breaks, per image: the names on the FAIL lines the negative control must see.
CONTROL_FAILURES = {'arm_vlog_f16.c': {'helium': ['arm_vlog_f16'], 'scalar': ['arm_vlog_f16']},
                    HEADER: {'helium': ['arm_vexp_f16', 'vlogq_f16', 'vtanhq_f16', 'arm_svm_sigmoid_predict_f16'],
                             'scalar': []}}


def f16_from_bits(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def f16_bits(value):
    """The float16 nearest to value (ties to even), as bits; infinity beyond the float16 range."""
    try:
        return struct.unpack('<H', struct.pack('<e', value))[0]
    except OverflowError:
        return F16_PLUS_INF if value > 0 else F16_MINUS_INF


def classify(bits):
    if bits & 0x7C00 != 0x7C00:
        return FINITE
    if bits & 0x03FF:
        return NAN
    return MINUS_INF if bits & 0x8000 else PLUS_INF


def log_reference(bits):
    """logf of a float16, rounded to float16: -inf for a zero of either sign, NaN for a negative or NaN input."""
    x = f16_from_bits(bits)
    if math.isnan(x) or (bits & 0x8000 and bits != 0x8000):
        return QNAN
    if x == 0.0:
        return F16_MINUS_INF
    return F16_PLUS_INF if math.isinf(x) else f16_bits(math.log(x))


def exp_reference(bits):
    """expf of a float16, rounded to float16: +inf from 11.09375 (0x498C) up, zero below -17.33."""
    x = f16_from_bits(bits)
    if math.isnan(x):
        return QNAN
    return F16_PLUS_INF if x > 12.0 else f16_bits(math.exp(x))


REFERENCES = (log_reference, exp_reference)


def tanh_reference(bits):
    """tanhf of a float16, rounded to float16: the sign of the input, a zero's too, and +-1 from TANH_ONE up."""
    x = f16_from_bits(bits)
    return QNAN if math.isnan(x) else f16_bits(math.tanh(x))


# The smallest float16 whose tanh rounds to 1: 4.5078125.
TANH_ONE = min(bits for bits in range(0x7C01) if tanh_reference(bits) == 0x3C00)


def class_table(reference):
    """The class of the reference of every float16, two bits each, four inputs to a byte."""
    classes = [classify(reference(bits)) for bits in range(65536)]
    return [sum(classes[i + k] << (2 * k) for k in range(4)) for i in range(0, 65536, 4)]


def log_edges():
    """Zeros, subnormals, negatives, infinities, NaN, and normals either side of 1."""
    bits = [0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0xFFFF, 0x0001, 0x8001, 0x0200, 0x02AB, 0x03FF,
            0x83FF, 0x0400, 0x8400, 0x0401, 0x7BFF, 0xFBFF]
    bits += [1 << k for k in range(1, 10)]
    bits += [f16_bits(v) for v in (1.0, -1.0, 0.5, 2.0, 2.71875, 1e-3, 1000.0, -1e-3)] + [0x3BFF, 0x3C01]
    return bits


def exp_edges():
    """Zeros, infinities, NaN, subnormals, the overflow threshold 0x498B/0x498C and the underflow range."""
    bits = [0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0xFFFF, 0x0001, 0x8001, 0x03FF, 0x0400, 0x7BFF,
            0xFBFF, 0x498A, 0x498B, 0x498C, 0x498D]
    bits += [f16_bits(v) for v in (1.0, -1.0, 0.5, 11.0, 11.5, 12.0, 16.0, 22.5, 100.0, 23000.0, -9.5, -9.75,
                                   -10.375, -10.5, -11.0, -17.25, -17.375, -18.0, -100.0, -23000.0)]
    return bits


EDGES = (log_edges, exp_edges)


def vector_lanes(values):
    """Pads with leading values to whole vectors, so that every value meets the Helium loop and none only the
    scalar tail (the n-length cases cover the tails)."""
    return values + values[:-len(values) % LANES]


def cases():
    """[(name, function, input bits)]: each function's edges in whole vectors, then blocks of every remainder
    drawn from the edges and from every bit pattern."""
    rng = random.Random(1616)
    out = []
    for fn, edges in enumerate(EDGES):
        pool = edges()
        out.append((f'{FUNCTIONS[fn]} edges', fn, vector_lanes(pool)))
        for n in SIZES:
            values = [rng.choice(pool) if rng.random() < 0.6 else rng.randrange(65536) for _ in range(n)]
            out.append((f'{FUNCTIONS[fn]} n{n}', fn, values))
    return out


def header(plan, image):
    data, rows = [], []
    for name, fn, values in plan:
        rows.append(f'    {{"{name}", {fn}, {len(data)}U, {len(values)}U}}')
        data += values
    text = [f'#define FM16_MAX_N {max(255, max(len(v) for _, _, v in plan))}U',
            f'#define FM16_CASE_COUNT {len(plan)}U',
            f'#define FM16_BOUND_ABS {BOUND["abs"]!r}',
            f'#define FM16_BOUND_REL {BOUND["rel"]!r}',
            f'#define FM16_TANH_ABS {TANH_BOUND["abs"]!r}',
            f'#define FM16_TANH_REL {TANH_BOUND["rel"]!r}',
            f'#define FM16_TANH_ONE 0x{TANH_ONE:04X}U',
            '#define FM16_OUTSIDE_LIMIT {' + ', '.join(f'{n}U' for n in OUTSIDE_LIMIT[image]) + '}',
            'typedef struct {\n    const char *name;\n    int fn;\n    uint32_t offset;\n    uint32_t n;\n} fm16_case_t;',
            f'static const uint16_t FM16_IN[{len(data)}] = {{\n'
            + ',\n'.join(f'    0x{v:04X}U' for v in data) + '\n};',
            'static const fm16_case_t FM16_CASES[] = {\n' + ',\n'.join(rows) + '\n};']
    for name, reference in zip(('FM16_LOG_CLASS', 'FM16_EXP_CLASS'), REFERENCES):
        table = class_table(reference)
        lines = [', '.join(f'0x{b:02X}' for b in table[i:i + 16]) for i in range(0, len(table), 16)]
        text.append(f'static const uint8_t {name}[{len(table)}] = {{\n    ' + ',\n    '.join(lines) + '\n};')
    return '\n'.join(text) + '\n'


def pass_line(case_count, image):
    return f'PASS: {case_count} float16 fast math cases, {5 if image == "helium" else 3} sweeps of 65536 inputs ' \
           f'({image})'


def scalar_kernel_flags(cflags):
    """The scalar image's flags for the float16 kernels: their plain C paths as the test framework's variant F
    builds them. Under -mcpu=cortex-m55+nomve Arm GNU 14.3.1 loads a float16 with the Advanced SIMD VLD1, which
    is undefined on the M55. The test itself handles float16 values as bits and is built for +nomve."""
    return ['-mcpu=cortex-m55' if f.startswith('-mcpu=') else f for f in cflags] + ['-DARM_MATH_AUTOVECTORIZE']


def control_failures(replaced, image):
    """The names the negative control must see on FAIL lines of an image, for the replaced file names."""
    return sorted({name for file in replaced for name in CONTROL_FAILURES.get(file, {}).get(image, [])})


def control_verdict(image, log, replaced, expected):
    """None when a negative control's image behaved as required, else the reason it did not.

    An image the replaced files break must print one summary FAIL line for each broken function, no other FAIL
    line (a reference or conversion self-check that fails means the test, not the kernel, is broken) and no PASS
    line; an image they leave alone must pass."""
    lines = [line.strip() for line in log.splitlines()]
    fails = [x for x in lines if x.startswith('FAIL:')]
    passes = [x for x in lines if x.startswith('PASS:')]
    wanted = control_failures(replaced, image)
    if not wanted:
        return None if passes == [expected] and not fails else 'did not pass'
    if passes:
        return 'reported PASS'
    matches = [FAIL_SUMMARY.fullmatch(x) for x in fails]
    other = [x for x, m in zip(fails, matches) if m is None]
    if other:
        return f'unexpected FAIL lines: {other}'
    named = sorted(m.group(1) for m in matches)
    if named != wanted:
        return f'failures reported for {", ".join(named) or "nothing"}, expected {", ".join(wanted)}'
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
                        help=f'Upstream kernel replacing the checkout file, one of {", ".join(KERNELS)} '
                             '(negative control; repeatable)')
    parser.add_argument('--vec-math-header', type=Path,
                        help=f'Upstream {HEADER}, included ahead of Include/ (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - set(KERNELS)
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    if args.vec_math_header is not None and args.vec_math_header.name != HEADER:
        parser.error(f'--vec-math-header must be a copy of {HEADER}')
    missing = [str(p) for p in list(replacements.values()) + [args.vec_math_header] if p and not p.is_file()]
    if missing:
        parser.error(f'replacement files not found: {missing}')
    replaced = sorted(replacements) + ([HEADER] if args.vec_math_header else [])
    if replaced and not any(control_failures(replaced, image) for image, _ in BUILDS):
        parser.error(f'a negative control needs an upstream arm_vlog_f16.c or {HEADER}')
    plan = cases()
    build_root = args.build_dir.resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    includes = []
    if args.vec_math_header is not None:
        (build_root / 'override').mkdir(exist_ok=True)
        shutil.copyfile(args.vec_math_header, build_root / 'override' / HEADER)
        includes.append(build_root / 'override')
    includes += [repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include']
    kernels = [replacements.get(k, repo / 'Source' / FM / k) for k in KERNELS] + [repo / 'Source' / SIGMOID]
    test = here / 'mve_fast_math_f16_exact.c'
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    problems = []
    for image, cpu in BUILDS:
        build = build_root / image
        build.mkdir(exist_ok=True)
        (build / 'fast_math_f16_cases.h').write_text(header(plan, image))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        cflags += ['-I' + str(Path(i).resolve()) for i in includes + [build]]
        kernel_flags = cflags if image == 'helium' else scalar_kernel_flags(cflags)
        # (source, object, flags): the kernels, the float16 tables, the test (its checks without -ffast-math,
        # which could fold the NaN tests) and the console; for Helium the test file a second time, as the
        # wrapper of the inline vlogq_f16 and vtanhq_f16 with the library's flags.
        units = [(k, build / (k.stem + '.o'), kernel_flags) for k in kernels]
        units += [(repo / 'Source/CommonTables/arm_common_tables_f16.c', build / 'arm_common_tables_f16.o', cflags),
                  (test, build / 'mve_fast_math_f16_exact.o', cflags + ['-fno-fast-math']),
                  (here / 'corstone300_console.c', build / 'corstone300_console.o', cflags)]
        if image == 'helium':
            units.append((test, build / 'vlogq_wrapper.o', cflags + ['-DFM16_VLOGQ_WRAPPER']))
        for source, obj, flags in units:
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
        elf = build / 'mve_fast_math_f16_exact.elf'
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(f'== {image} ({cpu})\n{log}')
        expected = pass_line(len(plan), image)
        # The UART shutdown path returns zero even when the test reports failure.
        if replaced:
            reason = control_verdict(image, log, replaced, expected)
            if reason:
                problems.append(f'{image}: {reason}')
        elif result.returncode or 'FAIL:' in log or expected not in [x.strip() for x in log.splitlines()]:
            problems.append(f'{image}: did not pass')
    if replaced:
        if problems:
            print('negative control did not fail as expected; ' + '; '.join(problems))
            return 1
        print('negative control failed as expected: ' + '; '.join(
            f'{image} {", ".join(control_failures(replaced, image)) or "passes"}' for image, _ in BUILDS))
        return 0
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
