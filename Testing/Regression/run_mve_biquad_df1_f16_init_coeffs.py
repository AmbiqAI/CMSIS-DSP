#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the float16 biquad DF1 init regression (arm_biquad_cascade_df1_mve_init_f16) on Corstone-300 (M55).

The Helium kernel filters eight samples at a time with 96 look-ahead coefficients per stage, which the init
derives from b0, b1, b2, a1, a2: sums of products up to the eighth degree. The init evaluates them in double,
every product and sum rounded in program order, and rounds each once to float16. stored() is that evaluation;
the image compares all 96 words of every stage with it bit for bit, and checks the instance, the cleared state
and guard words around everything the init writes. exact() is the same expression in exact rationals, rounded
once: plan() requires the two to agree in every class of coefficient sets but 'double_rule', whose sets are
built so that the double evaluation loses the bit that decides the float16 rounding.

The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain.
Two Helium images are built and run (BUILDS), with -ffast-math and with -ffp-contract=off; each must pass. The
look-ahead coefficients exist only in the Helium build, so there is no scalar image.

For the negative control, pass the unmodified upstream init through --source. It evaluates in float32, so both
images must fail, in coefficient words only, in every set of the class 'f32_tie' (a float32 sum lands on a
float16 tie the exact value is off) and in no set of the class 'dyadic' (exact in float32 in any order).
"""
import argparse
from fractions import Fraction
import math
import os
import random
import re
import struct
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INIT = 'FilteringFunctions/arm_biquad_cascade_df1_init_f16.c'
FUNCTION = 'arm_biquad_cascade_df1_mve_init_f16'
BUILDS = (('fast-math', ['-ffast-math']), ('strict', ['-ffp-contract=off']))
ROWS, COLS = 8, 12
WORDS = ROWS * COLS
MAX_STAGES = 4
# The stages of each init call, repeated over the sets of a class; 0 is a call that must write nothing.
STAGES = (1, 2, 0, 3, 4)
SUITE_PATTERNS = ('Testing/Patterns/DSP/Filtering/BIQUAD/BIQUADF16/BiquadCoefs1_f16.txt',
                  'Testing/Patterns/DSP/Filtering/BIQUAD/BIQUADF16/AllBiquadCoefs2_f16.txt')
INF, QNAN, SNAN, MAX, MIN, ONE = 0x7C00, 0x7E00, 0x7D01, 0x7BFF, 0x0001, 0x3C00
NEG = 0x8000
HALF = (11, -14, 15)      # significand bits, least and greatest exponent of a normal number
SINGLE = (24, -126, 127)
DOUBLE = (53, -1022, 1023)


def value(bits):
    """The float16 with these bits, as a Python float."""
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def is_nan(bits):
    return bits & 0x7C00 == 0x7C00 and bits & 0x03FF != 0


def is_finite(bits):
    return bits & 0x7C00 != 0x7C00


def nearest(q, fmt):
    """(significand, exponent) of the number of the format nearest to the Fraction q >= 0, ties to even:
    significand * 2**exponent, the significand below 2**bits. None when q rounds past the largest number."""
    bits, emin, emax = fmt
    if q < 0:
        raise ValueError('nearest() takes a magnitude')
    e = max(q.numerator.bit_length() - q.denominator.bit_length(), emin) if q else emin
    if q and Fraction(2) ** e > q and e > emin:
        e -= 1
    scaled = q / Fraction(2) ** (e - bits + 1)
    m, rest = divmod(scaled.numerator, scaled.denominator)
    if 2 * rest > scaled.denominator or (2 * rest == scaled.denominator and m & 1):
        m += 1
    if m == 1 << bits:
        m, e = m >> 1, e + 1
    return None if e > emax else (m, e - bits + 1)


def half_bits(q):
    """The bits of the float16 nearest to the Fraction q, ties to even; a zero is +0."""
    sign = NEG if q < 0 else 0
    r = nearest(abs(q), HALF)
    if r is None:
        return sign | INF
    m, e = r
    return sign | (m if m < 1024 else ((e + 25) << 10) | (m - 1024))


def round_double(x):
    """The bits a conversion of the double x to float16 stores: one rounding, ties to even. QNAN for a NaN."""
    if x != x:
        return QNAN
    try:
        return struct.unpack('<H', struct.pack('<e', x))[0]
    except OverflowError:
        return INF if x > 0 else NEG | INF


def layout(b0, b1, b2, a1, a2, zero):
    """coeffs[row][column] before the recurrence, as the init lays it out."""
    z = zero
    return [[z, z, z, z, z, z, z, b0, b1, b2, a1, a2], [z, z, z, z, z, z, b0, b1, b2, z, a2, z],
            [z, z, z, z, z, b0, b1, b2, z, z, z, z], [z, z, z, z, b0, b1, b2, z, z, z, z, z],
            [z, z, z, b0, b1, b2, z, z, z, z, z, z], [z, z, b0, b1, b2, z, z, z, z, z, z, z],
            [z, b0, b1, b2, z, z, z, z, z, z, z, z], [b0, b1, b2, z, z, z, z, z, z, z, z, z]]


def recurrence(c, a1, a2):
    """The init's sums in its program order. Row k of a column is output k's weight for that column's term."""
    for i in range(COLS):
        c[1][i] = c[1][i] + a1 * c[0][i]
        for k in range(2, ROWS):
            c[k][i] = c[k][i] + (a1 * c[k - 1][i] + a2 * c[k - 2][i])
    return c


def transposed(c, convert):
    """The 96 words in the order of arm_biquad_mod_coef_f16: coeffs[column][row]."""
    return [convert(c[k][i]) for i in range(COLS) for k in range(ROWS)]


def stored(coefs):
    """The 96 words the init stores for one stage {b0, b1, b2, a1, a2} (float16 bits): every product and sum
    rounded to double in program order, the result rounded once to float16."""
    b0, b1, b2, a1, a2 = (value(c) for c in coefs)
    return transposed(recurrence(layout(b0, b1, b2, a1, a2, 0.0), a1, a2), round_double)


def exact_values(coefs):
    """The look-ahead coefficients of a finite stage as exact rationals, coeffs[row][column]."""
    if not all(is_finite(c) for c in coefs):
        raise ValueError('the exact expression needs finite coefficients')
    b0, b1, b2, a1, a2 = (Fraction(value(c)) for c in coefs)
    return recurrence(layout(b0, b1, b2, a1, a2, Fraction(0)), a1, a2)


def exact(coefs):
    """The 96 words of the exact expression, each rounded once to float16. A zero is +0."""
    return transposed(exact_values(coefs), half_bits)


def agrees_with_exact(coefs):
    """Whether stored() is the exact expression rounded once; the sign of a zero is not compared."""
    return all(s == e or (s & 0x7FFF == 0 and e == 0) for s, e in zip(stored(coefs), exact(coefs)))


def bits_of(x):
    """The bits of the float16 nearest to a Python float."""
    return round_double(x)


def exactly(x):
    """bits_of(x) for an x that must be a float16."""
    bits = bits_of(x)
    if value(bits) != x:
        raise ValueError(f'{x!r} is not a float16')
    return bits


def suite_sets():
    """The stages of Arm's BIQUADF16 patterns."""
    sets = []
    for name in SUITE_PATTERNS:
        words = [int(line, 16) for line in (REPO / name).read_text().splitlines() if line.startswith('0x')]
        if not words or len(words) % 5:
            raise ValueError(f'{name} does not hold whole stages')
        sets += [tuple(words[i:i + 5]) for i in range(0, len(words), 5)]
    return sets


def is_stable(coefs):
    a1, a2 = value(coefs[3]), value(coefs[4])
    return abs(a2) < 1 and abs(a1) < 1 - a2


def stable_sets(count=128):
    rng, sets = random.Random(2309), []
    while len(sets) < count:
        a2 = rng.uniform(-0.98, 0.98)
        a1 = rng.uniform(-0.98, 0.98) * (1 - a2)
        coefs = tuple(bits_of(v) for v in (rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2), a1, a2))
        if is_stable(coefs):
            sets.append(coefs)
    return sets


def near_unstable_sets():
    """Pole pairs at radius 1 - 2**-j, j = 3..10, at eight angles, with the zeros on the unit circle."""
    sets = []
    for j in range(3, 11):
        r = 1 - 2.0 ** -j
        for step in range(8):
            theta = math.pi * (step + 0.5) / 8
            coefs = tuple(bits_of(v) for v in (1.0, -2 * math.cos(theta + 0.05), 1.0,
                                                    2 * r * math.cos(theta), -r * r))
            if not is_stable(coefs):
                raise ValueError(f'radius 1 - 2**-{j}, angle {step}: not stable in float16')
            sets.append(coefs)
    return sets


def bit_sets(count=96):
    rng, sets = random.Random(1123), []
    while len(sets) < count:
        coefs = tuple(rng.getrandbits(16) for _ in range(5))
        if all(is_finite(c) for c in coefs):
            sets.append(coefs)
    return sets


def dyadic_sets(count=16):
    """Multiples of 1/2 up to 2: every product and partial sum, in any order, fits a float32 significand."""
    rng, sets = random.Random(733), []
    for _ in range(count):
        sets.append(tuple(bits_of(rng.choice((-2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2))) for _ in range(5)))
    return sets


def magnitude_bound(coefs):
    """The largest sum of the magnitudes of the terms of any look-ahead coefficient."""
    b0, b1, b2, a1, a2 = (abs(Fraction(value(c))) for c in coefs)
    return max(max(row) for row in recurrence(layout(b0, b1, b2, a1, a2, Fraction(0)), a1, a2))


def boundary_set(e, m, sign, factors=(1, 1), shift=0):
    """{b0, b1, 0, a1, 0} with b1 = m units of 2**(e - 10) and a1 * b0 = factors[0] * factors[1] / 2**shift
    half units, both negated when sign is set. coeffs[7][1] = b1 + a1 * b0, exact in double."""
    total = e - 11 - shift
    x = total // 2
    a1 = exactly(factors[0] * 2.0 ** x)
    b0 = exactly(factors[1] * 2.0 ** (total - x)) | (NEG if sign else 0)
    b1 = exactly(m * 2.0 ** (e - 10)) | (NEG if sign else 0)
    return (b0, b1, 0, a1, 0)


def tie_sets():
    """b1 + a1 * b0 exactly halfway between two float16 numbers (m and m + 1 units of 2**(e - 10)), exact in
    double: coeffs[7][1] is the even one. Includes the subnormal steps and the tie that rounds to infinity."""
    sets = []
    for e, ms in ((-14, (0, 1, 2, 511, 1022, 1023, 1024, 1025, 2046, 2047)), (-13, (1024, 1025, 2046, 2047)),
                  (-5, (1024, 1025, 2046, 2047)), (0, (1024, 1025, 2046, 2047)), (1, (1024, 1025, 2046, 2047)),
                  (10, (1024, 1025, 2046, 2047)), (15, (1024, 1025, 2046, 2047))):
        sets += [boundary_set(e, m, sign) for m in ms for sign in (0, 1)]
    return sets


F32_ABOVE, F32_BELOW = (145, 113), (129, 127)   # 16385 and 16383: a tie plus and minus 2**-14 of half a unit


def f32_tie_sets():
    """b1 + a1 * b0 is 2**-15 of a float16 unit above (m even) or below (m odd) a tie. That is a quarter of a
    float32 unit: a float32 sum, fused or not, is the tie itself and rounds to the even neighbour, the wrong
    one; the double sum is exact."""
    sets = []
    for e in range(-14, 16, 3):
        for m, factors in ((1024, F32_ABOVE), (1500, F32_ABOVE), (2046, F32_ABOVE),
                           (1025, F32_BELOW), (1501, F32_BELOW), (2047, F32_BELOW)):
            sets += [boundary_set(e, m, sign, factors, 14) for sign in (0, 1)]
    return sets


def float32_row1(coefs):
    """coeffs[7][1] as any float32 evaluation of b1 + a1 * b0 stores it (the exact sum rounded to float32, which
    a fused multiply-add gives, when the product is exact in float32)."""
    b0, b1, _, a1, _ = (Fraction(value(c)) for c in coefs)
    product = a1 * b0
    r = nearest(abs(product), SINGLE)
    if r is None or Fraction(r[0]) * Fraction(2) ** r[1] != abs(product):
        raise ValueError('the product is not exact in float32')
    total = b1 + product
    m, e = nearest(abs(total), SINGLE)
    return half_bits((Fraction(m) * Fraction(2) ** e) * (-1 if total < 0 else 1))


def double_rule_sets():
    """coeffs[7][2] = b2 + a1 * (b1 + a1 * b0) + a2 * b0, where b2 + a2 * b0 is a float16 tie and the middle
    term, below 2**-42, is less than half a unit of the double sum: the double sum is the tie and rounds to the
    even neighbour, the exact value lies beyond it."""
    sets = []
    tiny = MIN
    for b2, b0 in ((32768.0, 32.0), (16384.0, 16.0), (49152.0, 32.0), (8192.0, 8.0)):
        for sign in (0, NEG):
            sets.append((bits_of(b0) | sign, tiny | sign, bits_of(b2) | sign, tiny, bits_of(0.5)))
    return sets


def cancellation_sets():
    """Sums that cancel: a2 = -a1**2 / 2 (output 7 has no a1 term left: an exact zero), and b1, b2 or a2 set to
    minus the float16 rounding of the terms they are added to, which leaves the rounding's remainder."""
    rng, sets = random.Random(4099), []
    for e in (-6, -5, -4, 1):
        a1, a2 = bits_of(45 * 2.0 ** e), bits_of(-2025 * 2.0 ** (2 * e - 1))
        sets.append((ONE, 0, 0, a1, a2))
        sets.append(tuple(bits_of(rng.uniform(-2, 2)) for _ in range(3)) + (a1, a2))
    for base in stable_sets(8):
        b0, b1, b2, a1, a2 = (Fraction(value(c)) for c in base)
        r1 = half_bits(-(a1 * b0))
        sets.append((base[0], r1, base[2], base[3], base[4]))
        r2 = half_bits(-(a1 * (b1 + a1 * b0) + a2 * b0))
        sets.append((base[0], base[1], r2, base[3], base[4]))
        sets.append((base[0], base[1], base[2], base[3], half_bits(-(a1 * a1))))
    return sets


def subnormal_sets():
    rng, sets = random.Random(881), []
    for i in range(40):
        a2 = rng.uniform(-0.98, 0.98)
        a = (bits_of(rng.uniform(-0.98, 0.98) * (1 - a2)), bits_of(a2))
        if i >= 32:
            a = tuple(rng.randrange(1, 0x0400) | rng.choice((0, NEG)) for _ in range(2))
        sets.append(tuple(rng.randrange(1, 0x0C00) | rng.choice((0, NEG)) for _ in range(3)) + a)
    return sets


def extreme_sets():
    palette = (MAX, NEG | MAX, MIN, NEG | MIN, 0, NEG, ONE, NEG | ONE, 0x0400, 0x7800)
    rng = random.Random(6007)
    sets = [(MAX,) * 5, (NEG | MAX,) * 5, (MAX, MAX, MAX, NEG | MAX, NEG | MAX), (MIN,) * 5, (NEG | MIN,) * 5]
    sets += [tuple(rng.choice(palette) for _ in range(5)) for _ in range(27)]
    return sets


def nonfinite_sets():
    base = tuple(bits_of(v) for v in (0.5, 0.25, 0.375, 0.5, -0.25))
    sets = [base[:p] + (special,) + base[p + 1:] for special in (INF, NEG | INF, QNAN, SNAN, NEG | QNAN)
            for p in range(5)]
    sets += [(INF, 0, 0, 0, 0), (0, 0, 0, INF, 0), (ONE, ONE, ONE, 0, NEG | INF), (INF, INF, INF, INF, NEG | INF)]
    return sets


def zero_sets():
    return [(0,) * 5, (NEG,) * 5, (ONE, NEG, 0, NEG, 0), (NEG | ONE, 0, NEG, 0, NEG)]


# (name, sets, relation of stored() to exact()): True they agree, False they differ, None not finite.
def classes():
    return (('suite', suite_sets(), True), ('stable', stable_sets(), True),
            ('near_unstable', near_unstable_sets(), True), ('bits', bit_sets(), True),
            ('dyadic', dyadic_sets(), True), ('tie', tie_sets(), True), ('f32_tie', f32_tie_sets(), True),
            ('double_rule', double_rule_sets(), False), ('cancellation', cancellation_sets(), True),
            ('subnormal', subnormal_sets(), True), ('extreme', extreme_sets(), True),
            ('nonfinite', nonfinite_sets(), None), ('zeros', zero_sets(), True))


def calls_for(first, count):
    """(first set, stages) of the init calls that take count sets from first on, in the sizes of STAGES."""
    out, i = [], 0
    while count > 0:
        n = min(STAGES[i % len(STAGES)], count)
        out.append((first, n))
        first += n
        count -= n
        i += 1
    return out


def plan():
    """(sets, calls): sets are (class index, {b0, b1, b2, a1, a2} bits); calls are (first set, stages)."""
    sets, calls = [], []
    for index, (name, members, agrees) in enumerate(classes()):
        if not members:
            raise ValueError(f'class {name} is empty')
        for coefs in members:
            if len(coefs) != 5 or any(not 0 <= c <= 0xFFFF for c in coefs):
                raise ValueError(f'class {name}: {coefs} is not five float16 words')
            if (agrees is None) != (not all(is_finite(c) for c in coefs)):
                raise ValueError(f'class {name}: {coefs} is in the wrong class for its finiteness')
            if agrees is not None and agrees_with_exact(coefs) != agrees:
                raise ValueError(f'class {name}: {coefs} does not relate to the exact expression as stated')
        if name == 'dyadic' and any(magnitude_bound(c) >= 1 << 16 for c in members):
            raise ValueError('a dyadic set leaves the float32 significand')
        if name == 'f32_tie' and any(float32_row1(c) == stored(c)[7 * ROWS + 1] for c in members):
            raise ValueError('an f32_tie set is right in float32')
        calls += calls_for(len(sets), len(members))
        sets += [(index, coefs) for coefs in members]
    if max(n for _, n in calls) > MAX_STAGES or sum(n for _, n in calls) != len(sets):
        raise ValueError('the calls do not cover the sets')
    return sets, calls


def header(sets, calls):
    def table(ctype, name, shape, rows):
        body = ',\n'.join('    {' + ', '.join(f'0x{w:04X}U' for w in row) + '}' for row in rows)
        return f'static const {ctype} {name}[{len(rows)}][{shape}] = {{\n{body}\n}};\n'

    names = [name for name, _, _ in classes()]
    text = (f'#define BQI_SETS {len(sets)}U\n#define BQI_MAX_STAGES {MAX_STAGES}U\n'
            f'#define BQI_WORDS {WORDS}U\n#define BQI_ROWS {ROWS}U\n')
    text += table('uint16_t', 'BQI_IN', 5, [coefs for _, coefs in sets])
    text += table('uint16_t', 'BQI_WANT', WORDS, [stored(coefs) for _, coefs in sets])
    text += (f'static const uint8_t BQI_CLASS[{len(sets)}] = {{\n    '
             + ', '.join(str(index) for index, _ in sets) + '\n};\n')
    text += (f'static const char *const BQI_CLASS_NAMES[{len(names)}] = {{\n    '
             + ', '.join(f'"{n}"' for n in names) + '\n};\n')
    rows = '\n'.join(f'    {{{first}, {stages}}},' for first, stages in calls)
    return text + f'static const bqi_call_t BQI_CALLS[{len(calls)}] = {{\n{rows}\n}};\n'


SET_LINE = re.compile(rf'FAIL: {FUNCTION} class=(\w+) set=(\d+) (\w+):')


def failures(log):
    """({check: set of (class name, set)}, other FAIL lines) from an image's log."""
    found, other = {}, []
    for line in (raw.strip() for raw in log.splitlines()):
        m = SET_LINE.match(line)
        if m:
            found.setdefault(m.group(3), set()).add((m.group(1), int(m.group(2))))
        elif line.startswith('FAIL:'):
            other.append(line)
    return found, other


SUMMARY = re.compile(rf'FAIL: {FUNCTION} (\d+) of (\d+) sets, (\d+) words, largest distance (\d+)$')


def control_verdict(log, sets):
    """Why an image's log of a negative control is not the float32 init's, or None when it is."""
    names = [name for name, _, _ in classes()]
    found, other = failures(log)
    if 'PASS:' in log:
        return 'the image reported PASS'
    if set(found) - {'coef', 'class'}:
        return f'unexpected checks failed: {sorted(set(found) - {"coef", "class"})}'
    failing = found.get('coef', set()) | found.get('class', set())
    known = {(names[index], n) for n, (index, _) in enumerate(sets)}
    if not failing <= known:
        return f'failures name sets that are not in the plan: {sorted(failing - known)[:3]}'
    ties = {s for s in known if s[0] == 'f32_tie'}
    if not ties <= failing:
        return f'{len(ties - failing)} of {len(ties)} f32_tie sets did not fail, first {sorted(ties - failing)[:3]}'
    dyadic = {s for s in failing if s[0] == 'dyadic'}
    if dyadic:
        return f'dyadic sets failed: {sorted(dyadic)[:3]}'
    summaries = [SUMMARY.match(line) for line in other]
    if len(other) != 1 or summaries[0] is None:
        return f'FAIL lines other than the per-set ones are {other}, expected one summary'
    if int(summaries[0].group(1)) != len(failing) or int(summaries[0].group(2)) != len(sets):
        return f'the summary {other[0]!r} does not count the {len(failing)} failing of {len(sets)} sets'
    return None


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
                        help='Upstream init replacing the checkout file of the same name (negative control)')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(INIT).name}
    if unknown:
        parser.error(f'--source names other than the init: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    control = bool(replacements)
    sources = [replacements.get(Path(INIT).name, REPO / 'Source' / INIT),
               here / 'mve_biquad_df1_f16_init_coeffs.c', here / 'corstone300_console.c']
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    sets, calls = plan()
    failed = False
    for image, flags in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'biquad_df1_f16_init_cases.h').write_text(header(sets, calls))
        cflags = ['-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', *flags,
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DBQI_IMAGE="{image}"']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in [build, REPO / 'Include', REPO / 'PrivateInclude', args.cmsis_core / 'Include',
                        device / 'Include']:
            cflags += ['-I' + str(include.resolve())]
        objects = []
        for source in sources:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_biquad_df1_f16_init_coeffs.elf'
        subprocess.run([args.linker, '-mcpu=cortex-m55', '-mthumb', '-mfloat-abi=hard', *objects,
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        expected = f'PASS: {len(sets)} biquad DF1 f16 init coefficient sets ({image})'
        # The UART shutdown path returns zero even when the test reports failure.
        if control:
            verdict = control_verdict(log, sets)
            if verdict:
                print(f'negative control did not fail as expected ({image}): {verdict}')
                raise SystemExit(1)
            print(f'negative control failed as expected ({image})')
        elif result.returncode or 'FAIL:' in log or expected not in log:
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
