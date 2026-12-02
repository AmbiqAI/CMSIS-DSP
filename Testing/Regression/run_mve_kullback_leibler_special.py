#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the special-input regression of arm_kullback_leibler_f16 and arm_kullback_leibler_f32 on
Corstone-300 (M55).

The plain C path sums pA * logf(pB / pA) and returns the negated sum. Its Helium loop multiplies pB by a Newton
reciprocal of pA, which returned the largest float for a zero pA, so a zero in the first vector added a term of
zero where the plain C path returns NaN, and which is not a reciprocal for a subnormal, a large or an infinite
pA; the float16 quotient also overflows where the float32 one of the plain C path does not.

The model here (term, result) is the plain C expression in IEEE arithmetic, rounded as the kernel's type rounds.
A NaN result needs a NaN, an infinite one the same infinity, a finite one a finite result, within the bound of
Arm's StatsTests suite for the type (BOUND) where bounded() and the image's sweeps hold it to that. The image
runs
 - the cases of cases(): every pair of SPECIAL values in every lane and every tail position of a vector and a
   tail among ordinary values, two special pairs in one call, and probability vectors of every length from 0
   to 17 and of 23, 32 and 33;
 - sweeps of its own: each float16 pattern (for float32 each sign and exponent with four mantissas) as pA, and
   as pB, against the fixed values of SWEEP_FIXED, in a lane of a vector of ordinary values (the lane its bits
   choose; every lane for float32). The image computes their expected results with the same model in C, and
   checks that model against this one on every case.

Two images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve, the kernels' plain C
paths; the float16 kernel as the test framework's variant F builds it); each must pass. The regression compiles
with the given compiler (Arm GNU or an ATfE clang) and the library's -ffast-math, and links with an Arm GNU
toolchain.

Negative control: pass the unmodified upstream arm_kullback_leibler_f16.c and arm_kullback_leibler_f32.c through
--source. The Helium image must then report each replaced kernel failing, on cases and on sweep vectors, with no
other FAIL line and no PASS line, and the scalar image must pass (control_verdict).
"""
import argparse
import math
import os
import random
import re
import struct
import subprocess
from pathlib import Path

ST = 'StatisticsFunctions/'
KERNELS = {'f16': 'arm_kullback_leibler_f16.c', 'f32': 'arm_kullback_leibler_f32.c'}
FUNCTIONS = {'f16': 'arm_kullback_leibler_f16', 'f32': 'arm_kullback_leibler_f32'}
TYPES = ('f16', 'f32')
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
LANES = {'f16': 8, 'f32': 4}
PACK = {'f16': ('<e', '<H'), 'f32': ('<f', '<I')}
DIGITS = {'f16': 4, 'f32': 8}
# |result - reference| <= abs + rel * |reference|. StatsTestsF16.cpp: ABS_KULLBACK_ERROR and REL_KULLBACK_ERROR.
# StatsTestsF32.cpp: REL_ERROR; its absolute term is the rounding of 33 float32 terms below 1, for a
# reference at zero.
BOUND = {'f16': {'abs': 1.0e-2, 'rel': 5.0e-3}, 'f32': {'abs': 4.0e-6, 'rel': 1.0e-5}}
FINITE, PLUS_INF, MINUS_INF, NAN = 0, 1, 2, 3
MAX_N = 33
# Ordinary values around a special pair: BASE_ROWS rows of MAX_N probabilities for each vector.
BASE_ROWS = 4
PROBABILITY_SIZES = list(range(0, 18)) + [23, 32, 33]
PROBABILITY_REPEATS = 4
DOUBLE_CASES = 160
NONE = 0xFF
# The partial sums of a finite reference stay under half the type's range, so that the class of a call with up
# to two large terms does not depend on the order of the sum.
SUM_LIMIT = {'f16': 3.0e4, 'f32': 1.5e38}
# Zeros, the smallest, a middle and the largest subnormal, the smallest normal, probabilities, values from 2^13
# up (the reciprocal's estimate leaves the normals from 2^14, or 2^126), negatives, infinities and NaN.
SPECIAL = {
    'f16': {'a': [0x0000, 0x8000, 0x0001, 0x0155, 0x03FF, 0x0400, 0x3400, 0x3C00, 0x7000, 0x7400, 0x7BFF, 0xB400,
                  0x8155, 0x7C00, 0xFC00, 0x7E00],
            'b': [0x0000, 0x8000, 0x0001, 0x0155, 0x03FF, 0x0400, 0x3400, 0x3C00, 0x7BFF, 0xB400, 0x7C00, 0xFC00,
                  0x7E00]},
    'f32': {'a': [0x00000000, 0x80000000, 0x00000001, 0x002AAAAA, 0x007FFFFF, 0x00800000, 0x3E800000, 0x3F800000,
                  0x7E000000, 0x7E800000, 0x7F7FFFFF, 0xBE800000, 0x802AAAAA, 0x7F800000, 0xFF800000, 0x7FC00000],
            'b': [0x00000000, 0x80000000, 0x00000001, 0x002AAAAA, 0x007FFFFF, 0x00800000, 0x3E800000, 0x3F800000,
                  0x7F7FFFFF, 0xBE800000, 0x7F800000, 0xFF800000, 0x7FC00000]},
}
# The other element of the lane a sweep of the image puts its patterns in: zero, a subnormal, a probability and
# the largest finite value.
SWEEP_FIXED = {'f16': [0x0000, 0x0155, 0x3400, 0x7BFF], 'f32': [0x00000000, 0x002AAAAA, 0x3E800000, 0x7F7FFFFF]}
F32_SWEEP_MANTISSAS = [0x000000, 0x000001, 0x400000, 0x7FFFFF]
# Calls of one sweep: every float16 pattern in one lane, each float32 pattern in each of the four lanes.
SWEEP_PATTERNS = {'f16': 65536, 'f32': 2 * 256 * len(F32_SWEEP_MANTISSAS) * LANES['f32']}
FAIL_SUMMARY = re.compile(r'FAIL: (\S+) (\d+) of \d+ cases, (\d+) of \d+ sweep vectors')


def from_bits(kind, bits):
    code, word = PACK[kind]
    return struct.unpack(code, struct.pack(word, bits))[0]


def to_bits(kind, value):
    """The bits of value, which is a value of the type, an infinity or a NaN."""
    code, word = PACK[kind]
    if value != value:
        return 0x7E00 if kind == 'f16' else 0x7FC00000
    return struct.unpack(word, struct.pack(code, value))[0]


def rounded(kind, value):
    """value rounded to the type, to nearest and ties to even; an infinity beyond its range."""
    if value != value or math.isinf(value):
        return value
    code, _ = PACK[kind]
    try:
        return struct.unpack(code, struct.pack(code, value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def quotient(b, a):
    """b / a in float32, as IEEE 754 divides: an infinity for a zero divisor, NaN for 0/0 and inf/inf."""
    if a != a or b != b or (a == 0.0 and b == 0.0) or (math.isinf(a) and math.isinf(b)):
        return math.nan
    if a == 0.0:
        return math.copysign(math.inf, b) * math.copysign(1.0, a)
    return rounded('f32', b / a)


def logarithm(x):
    """logf: -inf for a zero of either sign, NaN for a negative input, +inf for +inf."""
    if x != x or x < 0.0:
        return math.nan
    if x == 0.0:
        return -math.inf
    return x if math.isinf(x) else rounded('f32', math.log(x))


def factors(kind, a_bits, b_bits):
    """(pA, logf(pB / pA)) as the plain C path of the type computes them: the float16 kernel divides in float32
    and rounds the logarithm to float16."""
    a, b = from_bits(kind, a_bits), from_bits(kind, b_bits)
    return a, rounded(kind, logarithm(quotient(b, a)))


def term(kind, a_bits, b_bits):
    """pA * logf(pB / pA), rounded to the type."""
    a, logarithm_ = factors(kind, a_bits, b_bits)
    return rounded(kind, a * logarithm_)


def classified(kind, value):
    if value != value:
        return NAN
    if math.isinf(value):
        return PLUS_INF if value > 0 else MINUS_INF
    return FINITE


def result(kind, a, b, fused=False):
    """The plain C result for the vectors of bits a and b: (class, bits, the largest partial sum's magnitude).
    fused adds each product to the sum before it is rounded, as a compiler that contracts the two may."""
    accum, largest = 0.0, 0.0
    for pa, pb in zip(a, b):
        if fused:
            value, logarithm_ = factors(kind, pa, pb)
            accum = rounded(kind, accum + value * logarithm_)
        else:
            accum = rounded(kind, accum + term(kind, pa, pb))
        if accum == accum and not math.isinf(accum):
            largest = max(largest, abs(accum))
    return classified(kind, -accum), to_bits(kind, -accum), largest


def settled(kind, a, b):
    """Whether the class of the result is the same in every arithmetic the paths may use. A product beyond the
    type's range is an infinity that meets the opposite infinity as NaN, but added to that infinity before it
    is rounded it leaves it; and a finite sum near the range overflows in one order of the terms only."""
    plain, fused = result(kind, a, b), result(kind, a, b, fused=True)
    return plain[0] == fused[0] and max(plain[2], fused[2]) < SUM_LIMIT[kind]


def loop_range(kind, a_bits):
    """Whether pA is one the Helium loop inverts: a normal below 2^14, or 2^126."""
    smallest, limit = (0x0400, 0x7400) if kind == 'f16' else (0x00800000, 0x7E800000)
    return smallest <= a_bits < limit


def bounded(kind, a):
    """Whether a finite result of the vector of bits a is held to BOUND: not when a float16 pA above 1 takes
    the Helium loop, whose float16 logarithm is up to 2 % off (-17200 for 8192 * logf(65504 / 8192) = -17024);
    the bound is the suite's, for probabilities."""
    return kind != 'f16' or not any(loop_range(kind, v) and v > to_bits(kind, 1.0) for v in a)


def normal_floor(kind):
    return from_bits(kind, 0x0400 if kind == 'f16' else 0x00800000)


def probabilities(kind, rng, n, peaked):
    """n probabilities that sum to 1 before rounding, as bits; each is a normal of the type. A peaked vector
    has most of its mass in a few elements."""
    raw = [math.exp(8.0 * rng.random()) if peaked else rng.random() + 1.0e-3 for _ in range(n)]
    total = sum(raw)
    floor = 2.0 * normal_floor(kind)
    return [to_bits(kind, rounded(kind, max(v / total, floor))) for v in raw]


def base_rows(kind):
    """[(A row, B row)]: the ordinary values of the special cases and of the image's sweeps (the first
    BASE_ROWS rows, each holding MAX_N probabilities of a 12-element vector, so that the terms are of the size
    of the suite's), then one row for each probability vector of probability_plan()."""
    rng = random.Random(3200 + LANES[kind])
    rows = []
    for _ in range(BASE_ROWS):
        a, b = [], []
        while len(a) < MAX_N:
            a += probabilities(kind, rng, 12, False)
            b += probabilities(kind, rng, 12, False)
        rows.append((a[:MAX_N], b[:MAX_N]))
    for n, repeat in probability_plan():
        peaked = repeat >= PROBABILITY_REPEATS // 2
        rows.append(tuple(probabilities(kind, rng, n, peaked) + [0] * (MAX_N - n) for _ in range(2)))
    return rows


def probability_plan():
    return [(n, repeat) for n in PROBABILITY_SIZES for repeat in range(PROBABILITY_REPEATS)]


def pairs(kind):
    """Every (pA, pB) of the special values."""
    return [(a, b) for a in SPECIAL[kind]['a'] for b in SPECIAL[kind]['b']]


def single_shapes(kind):
    """(n, position) of a special pair: each lane of a vector and each element of the longest tail after it,
    the one-element call, a lane of a second vector and the tail after two vectors."""
    lanes = LANES[kind]
    whole = 2 * lanes - 1
    return [(whole, p) for p in range(whole)] + [(1, 0), (2 * lanes + 1, lanes + 3), (2 * lanes + 1, 2 * lanes)]


def vectors(kind, rows, case):
    """The two input vectors of a case, as the image forms them."""
    n, base, places = case
    a, b = list(rows[base][0][:n]), list(rows[base][1][:n])
    for position, pair in places:
        a[position], b[position] = pairs(kind)[pair]
    return a, b


def cases(kind):
    """[(n, base row, [(position, pair index)])]: single special pairs, two special pairs, probability
    vectors. A case whose class is not settled() is left out."""
    rng = random.Random(1700 + LANES[kind])
    rows = base_rows(kind)
    count = len(pairs(kind))
    out = []
    for pair in range(count):
        for k, (n, position) in enumerate(single_shapes(kind)):
            out.append((n, (pair + k) % BASE_ROWS, [(position, pair)]))
    for _ in range(DOUBLE_CASES):
        n = rng.randrange(2, 2 * LANES[kind] + 2)
        first, second = rng.sample(range(n), 2)
        out.append((n, rng.randrange(BASE_ROWS), [(first, rng.randrange(count)), (second, rng.randrange(count))]))
    out += [(n, BASE_ROWS + k, []) for k, (n, _) in enumerate(probability_plan())]
    return [c for c in out if settled(kind, *vectors(kind, rows, c))]


def expected(kind, rows, case):
    cls, bits, _ = result(kind, *vectors(kind, rows, case))
    return cls, bits


def sweep_vectors(kind):
    """The number of calls of the image's sweeps of a type: pA swept and pB swept, against each fixed value."""
    return 2 * len(SWEEP_FIXED[kind]) * SWEEP_PATTERNS[kind]


def hex_rows(values, digits, per_line):
    lines = [', '.join(f'0x{v:0{digits}X}U' for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
    return '    ' + ',\n    '.join(lines)


def header():
    text = [f'#define KLS_MAX_N {MAX_N}U', f'#define KLS_BASE_ROWS {BASE_ROWS}U', f'#define KLS_NONE {NONE}U',
            'typedef struct {\n    uint8_t n;\n    uint8_t base;\n    uint8_t position[2];\n    uint8_t pair[2];\n'
            '    uint8_t expected_class;\n    uint8_t bounded;\n    uint32_t expected_bits;\n} kls_case_t;']
    for kind in TYPES:
        tag, digits = kind.upper(), DIGITS[kind]
        word = 'uint16_t' if kind == 'f16' else 'uint32_t'
        rows, plan, found = base_rows(kind), cases(kind), pairs(kind)
        if len(rows) > NONE or len(found) >= NONE:
            raise ValueError('a row or pair index does not fit a byte')
        text += [f'#define KLS_{tag}_BOUND_ABS {BOUND[kind]["abs"]!r}', f'#define KLS_{tag}_BOUND_REL {BOUND[kind]["rel"]!r}',
                 f'#define KLS_{tag}_SUM_LIMIT {SUM_LIMIT[kind]!r}',
                 f'#define KLS_{tag}_CASE_COUNT {len(plan)}U', f'#define KLS_{tag}_SWEEP_VECTORS {sweep_vectors(kind)}U']
        for name, column in (('A', 0), ('B', 1)):
            body = ',\n'.join('    {\n' + hex_rows(row[column], digits, 8 if kind == 'f16' else 6).replace('    ', '        ')
                              + '\n    }' for row in rows)
            text.append(f'static const {word} KLS_{tag}_BASE_{name}[{len(rows)}][KLS_MAX_N] = {{\n{body}\n}};')
        text.append(f'static const {word} KLS_{tag}_PAIRS[{len(found)}][2] = {{\n'
                    + ',\n'.join(f'    {{0x{a:0{digits}X}U, 0x{b:0{digits}X}U}}' for a, b in found) + '\n};')
        text.append(f'static const {word} KLS_{tag}_SWEEP_FIXED[{len(SWEEP_FIXED[kind])}] = {{\n'
                    + hex_rows(SWEEP_FIXED[kind], digits, 8) + '\n};')
        lines = []
        for case in plan:
            n, base, places = case
            cls, bits = expected(kind, rows, case)
            slots = places + [(NONE, NONE)] * (2 - len(places))
            held = int(bounded(kind, vectors(kind, rows, case)[0]))
            lines.append(f'    {{{n}U, {base}U, {{{slots[0][0]}U, {slots[1][0]}U}}, {{{slots[0][1]}U, {slots[1][1]}U}}, '
                         f'{cls}U, {held}U, 0x{bits:0{digits}X}U}}')
        text.append(f'static const kls_case_t KLS_{tag}_CASES[] = {{\n' + ',\n'.join(lines) + '\n};')
    text.append('static const uint32_t KLS_F32_SWEEP_MANTISSAS[] = {\n' + hex_rows(F32_SWEEP_MANTISSAS, 6, 8) + '\n};')
    return '\n'.join(text) + '\n'


def pass_line(image):
    total = sum(len(cases(kind)) for kind in TYPES)
    return f'PASS: {total} Kullback-Leibler cases, {sum(sweep_vectors(kind) for kind in TYPES)} sweep vectors ({image})'


def scalar_kernel_flags(cflags):
    """The scalar image's flags for the float16 kernel: its plain C path as the test framework's variant F
    builds it. Under -mcpu=cortex-m55+nomve Arm GNU 14.3.1 loads a float16 with the Advanced SIMD VLD1, which
    is undefined on the M55. The test itself handles float16 values as bits and is built for +nomve."""
    return ['-mcpu=cortex-m55' if f.startswith('-mcpu=') else f for f in cflags] + ['-DARM_MATH_AUTOVECTORIZE']


def control_verdict(image, log, replaced, expected_pass):
    """None when a negative control's image behaved as required, else the reason it did not.

    The upstream kernels differ in their Helium paths only. The Helium image must print one summary FAIL line
    for each replaced kernel, with failing cases and failing sweep vectors, no other FAIL line (the image's
    model disagreeing with the runner's means the test is broken, not the kernel) and no PASS line; the scalar
    image must pass."""
    lines = [line.strip() for line in log.splitlines()]
    fails = [x for x in lines if x.startswith('FAIL:')]
    passes = [x for x in lines if x.startswith('PASS:')]
    if image != 'helium':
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
    if any(int(m.group(k)) == 0 for m in matches for k in (2, 3)):
        return 'the cases or the sweeps of a kernel did not fail'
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
    sources = {kind: replacements.get(KERNELS[kind], repo / 'Source' / ST / KERNELS[kind]) for kind in TYPES}
    build_root = args.build_dir.resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    (build_root / 'kullback_leibler_cases.h').write_text(header())
    includes = [build_root, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                device / 'Include']
    test = here / 'mve_kullback_leibler_special.c'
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
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        cflags += ['-I' + str(Path(i).resolve()) for i in includes]
        f16_flags = cflags if image == 'helium' else scalar_kernel_flags(cflags)
        # (source, object, flags): the kernels, the float16 table of the Helium logarithm, the test (its checks
        # and its model without -ffast-math, which could fold them), the test file a second time as the caller
        # of the float16 kernel, which returns a float16 and is built with that kernel's flags, and the console.
        units = [(sources['f16'], build / 'arm_kullback_leibler_f16.o', f16_flags),
                 (sources['f32'], build / 'arm_kullback_leibler_f32.o', cflags),
                 (repo / 'Source/CommonTables/arm_common_tables_f16.c', build / 'arm_common_tables_f16.o', cflags),
                 (repo / 'Source/CommonTables/arm_common_tables.c', build / 'arm_common_tables.o', cflags),
                 (test, build / 'mve_kullback_leibler_special.o', cflags + ['-fno-fast-math']),
                 (test, build / 'f16_caller.o', f16_flags + ['-DKLS_F16_CALLER']),
                 (here / 'corstone300_console.c', build / 'corstone300_console.o', cflags)]
        for source, obj, flags in units:
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
        elf = build / 'mve_kullback_leibler_special.elf'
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
        wanted = pass_line(image)
        # The UART shutdown path returns zero even when the test reports failure.
        if replaced:
            reason = control_verdict(image, log, replaced, wanted)
            if reason:
                problems.append(f'{image}: {reason}')
        elif completed.returncode or 'FAIL:' in log or wanted not in [x.strip() for x in log.splitlines()]:
            problems.append(f'{image}: did not pass')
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
