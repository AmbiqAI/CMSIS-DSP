#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the coefficient model, the case plan and the control verdict of
run_mve_biquad_df1_f16_init_coeffs.py:
python3 -m unittest Testing/Regression/test_run_mve_biquad_df1_f16_init_coeffs.py"""
from fractions import Fraction
import math
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_biquad_df1_f16_init_coeffs as bq  # noqa: E402

SETS, CALLS = bq.plan()
NAMES = [name for name, _, _ in bq.classes()]
BY_CLASS = {name: [coefs for index, coefs in SETS if NAMES[index] == name] for name in NAMES}
FINITE = [coefs for coefs in (c for _, c in SETS) if all(bq.is_finite(w) for w in coefs)]
W71 = 7 * bq.ROWS + 1   # coeffs[7][1] = b1 + a1 * b0


def word(column, row):
    return column * bq.ROWS + row


def as_fraction(bits):
    return Fraction(bq.value(bits))


def double_of(q):
    """The double nearest to the Fraction q, ties to even, by exact arithmetic; None past the largest double."""
    r = bq.nearest(abs(q), bq.DOUBLE)
    if r is None:
        return None
    return math.ldexp(r[0], r[1]) * (-1 if q < 0 else 1)


def rounded_recurrence(coefs):
    """stored() with every product and sum rounded to double by exact rational arithmetic."""
    b0, b1, b2, a1, a2 = (as_fraction(c) for c in coefs)

    def op(q):
        d = double_of(q)
        if d is None:
            raise OverflowError
        return Fraction(d)

    c = bq.layout(b0, b1, b2, a1, a2, Fraction(0))
    for i in range(bq.COLS):
        c[1][i] = op(c[1][i] + op(a1 * c[0][i]))
        for k in range(2, bq.ROWS):
            c[k][i] = op(c[k][i] + op(op(a1 * c[k - 1][i]) + op(a2 * c[k - 2][i])))
    return bq.transposed(c, bq.half_bits)


def log_line(name, n, kind='coef'):
    return (f'FAIL: {bq.FUNCTION} class={name} set={n} {kind}: 7 of 96 words differ, 0 in infinity or NaN, '
            'largest distance 1; coeffs[7][1] is 0x3C00, expected 0x3C01')


def upstream_log(extra=(), drop=(), summary=None):
    failing = [(NAMES[index], n) for n, (index, _) in enumerate(SETS) if NAMES[index] == 'f32_tie']
    failing = [f for f in failing if f not in drop] + list(extra)
    lines = [log_line(name, n) for name, n in failing]
    lines.append(summary or f'FAIL: {bq.FUNCTION} {len(failing)} of {len(SETS)} sets, 840 words, largest distance 1')
    return '\n'.join(lines) + '\n'


class Rounding(unittest.TestCase):
    def test_half_bits_is_the_identity_on_every_float16(self):
        for bits in range(0x10000):
            if bq.is_finite(bits) and bits != bq.NEG:
                self.assertEqual(bq.half_bits(as_fraction(bits)), bits, hex(bits))
        self.assertEqual(bq.half_bits(Fraction(0)), 0)

    def test_every_rounding_boundary_of_float16(self):
        """At each of the 31744 boundaries between adjacent magnitudes, and in the doubles next to it on both
        sides, the conversion of the model (round_double) and the exact rounding (half_bits) give the same
        word: the neighbour below, the even neighbour, the neighbour above. Both signs."""
        for low in range(0x7C00):
            lo, hi = as_fraction(low), (as_fraction(low + 1) if low + 1 < 0x7C00 else Fraction(65536))
            tie = (lo + hi) / 2
            tie_d = double_of(tie)
            self.assertEqual(Fraction(tie_d), tie)
            below, above = math.nextafter(tie_d, 0.0), math.nextafter(tie_d, math.inf)
            self.assertTrue(lo < Fraction(below) < tie < Fraction(above) < hi)
            even = low if low % 2 == 0 else low + 1
            for sign, flip in ((1, 0), (-1, bq.NEG)):
                for x, want in ((below, low), (tie_d, even), (above, low + 1)):
                    with self.subTest(low=hex(low), x=x * sign):
                        self.assertEqual(bq.round_double(x * sign), want | flip)
                        self.assertEqual(bq.half_bits(Fraction(x) * sign), want | flip)

    def test_round_double_special_values(self):
        self.assertEqual(bq.round_double(math.inf), bq.INF)
        self.assertEqual(bq.round_double(-math.inf), bq.NEG | bq.INF)
        self.assertEqual(bq.round_double(1e300), bq.INF)
        self.assertEqual(bq.round_double(-1e300), bq.NEG | bq.INF)
        self.assertEqual(bq.round_double(65519.99), bq.MAX)
        self.assertEqual(bq.round_double(65520.0), bq.INF)
        self.assertEqual(bq.round_double(math.nan), bq.QNAN)
        self.assertEqual(bq.round_double(-0.0), bq.NEG)
        self.assertEqual(bq.round_double(2.0 ** -25), 0)
        self.assertEqual(bq.round_double(math.nextafter(2.0 ** -25, 1.0)), 1)
        self.assertEqual(bq.round_double(1e-300), 0)

    def test_nearest_rounds_to_single_and_double(self):
        for x in (1.0, 0.1, 1 / 3, 65519.99, 5e-324, 2.0 ** -1074 * 3, 1.7976931348623157e308):
            m, e = bq.nearest(Fraction(x), bq.DOUBLE)
            self.assertEqual(math.ldexp(m, e), x)
            single = struct.unpack('<f', struct.pack('<f', x))[0] if x < 1e38 else None
            r = bq.nearest(Fraction(x), bq.SINGLE)
            self.assertEqual(None if r is None else math.ldexp(*r), single)
        self.assertIsNone(bq.nearest(Fraction(2) ** 1024, bq.DOUBLE))
        with self.assertRaises(ValueError):
            bq.nearest(Fraction(-1), bq.HALF)


class Model(unittest.TestCase):
    def test_stored_is_the_double_evaluation_in_program_order(self):
        """Every product and sum of every finite set, rounded to double by exact rational arithmetic, gives the
        words of stored(): the expectation does not depend on the host's floating point."""
        for coefs in FINITE:
            with self.subTest(coefs=coefs):
                want = rounded_recurrence(coefs)
                got = bq.stored(coefs)
                self.assertTrue(all(g == w or (g == bq.NEG and w == 0) for g, w in zip(got, want)))

    def test_exact_coefficients_are_the_filter_look_ahead(self):
        """Eight outputs of the direct form I recurrence, from any history and inputs, are the sums the Helium
        kernel forms from the exact coefficients: column i weights X7..X0, x[n-1], x[n-2], y[n-1], y[n-2]."""
        for coefs in BY_CLASS['dyadic'] + BY_CLASS['stable'][:8]:
            b0, b1, b2, a1, a2 = (as_fraction(c) for c in coefs)
            c = bq.exact_values(coefs)
            x = [Fraction(n, 7) for n in (3, -5, 2, 9, -4, 6, 1, -8)]
            xn1, xn2, yn1, yn2 = Fraction(5, 3), Fraction(-7, 3), Fraction(2, 9), Fraction(-4, 9)
            terms = x[::-1] + [xn1, xn2, yn1, yn2]
            x1, x2, y1, y2 = xn1, xn2, yn1, yn2
            for k in range(bq.ROWS):
                y = b0 * x[k] + b1 * x1 + b2 * x2 + a1 * y1 + a2 * y2
                self.assertEqual(sum(c[k][i] * terms[i] for i in range(bq.COLS)), y)
                x2, x1, y2, y1 = x1, x[k], y1, y

    def test_layout_and_transposition(self):
        coefs = tuple(bq.exactly(v) for v in (0.5, 0.25, 0.375, 0.5, -0.25))
        words = bq.stored(coefs)
        self.assertEqual(len(words), bq.WORDS)
        # Output 0: b0 on X0 (column 7), b1, b2, a1, a2 on the history (columns 8-11); nothing on X1..X7.
        self.assertEqual([words[word(i, 0)] for i in range(bq.COLS)], [0] * 7 + list(coefs))
        # Output 7 weights X7 (column 0) with b0 alone.
        self.assertEqual(words[word(0, 7)], coefs[0])
        self.assertEqual(words[W71], bq.exactly(0.25 + 0.5 * 0.5))
        self.assertEqual(words[word(10, 1)], bq.exactly(-0.25 + 0.5 * 0.5))
        self.assertEqual(words[word(11, 1)], bq.exactly(0.5 * -0.25))
        self.assertEqual(words, bq.exact(coefs))

    def test_special_values_follow_ieee(self):
        inf, zero = bq.INF, 0
        words = bq.stored((inf, zero, zero, zero, zero))
        self.assertEqual(words[word(7, 0)], inf)
        # a1 = 0 times an infinite b0 is a NaN.
        self.assertTrue(bq.is_nan(words[W71]))
        words = bq.stored((bq.ONE, 0, 0, bq.NEG | bq.ONE, 0))
        # 0 + (-1 * 0) is +0, a copied -0 stays -0.
        self.assertEqual(words[word(0, 0)], 0)
        self.assertEqual(bq.stored((bq.NEG,) * 5)[word(7, 0)], bq.NEG)
        self.assertEqual(bq.stored((bq.SNAN, 0, 0, 0, 0))[word(7, 0)], bq.QNAN)
        with self.assertRaises(ValueError):
            bq.exact((inf, 0, 0, 0, 0))


class Classes(unittest.TestCase):
    def test_counts(self):
        self.assertEqual({name: len(sets) for name, sets in BY_CLASS.items()},
                         {'suite': 141, 'stable': 128, 'near_unstable': 64, 'bits': 96, 'dyadic': 16, 'tie': 68,
                          'f32_tie': 120, 'double_rule': 8, 'cancellation': 32, 'subnormal': 40, 'extreme': 32,
                          'nonfinite': 29, 'zeros': 4})
        self.assertEqual(len(SETS), 778)
        self.assertEqual(len(FINITE), 778 - 29)

    def test_double_evaluation_against_the_exact_expression(self):
        """The stored word is the exact expression rounded once to float16 in every finite set but the eight of
        'double_rule', where it is the neighbour: 6 words of each, one unit away."""
        differing = {}
        for index, coefs in SETS:
            if not all(bq.is_finite(w) for w in coefs):
                continue
            pairs = [(s, e) for s, e in zip(bq.stored(coefs), bq.exact(coefs)) if s != e and s & 0x7FFF]
            if pairs:
                differing.setdefault(NAMES[index], []).append(pairs)
        self.assertEqual(set(differing), {'double_rule'})
        self.assertEqual(len(differing['double_rule']), 8)
        for pairs in differing['double_rule']:
            self.assertEqual(len(pairs), 6)
            self.assertTrue(all(abs(s - e) == 1 for s, e in pairs))

    def test_double_rule_sets_sit_on_a_tie_in_double(self):
        for coefs in BY_CLASS['double_rule']:
            b0, b1, b2, a1, a2 = (as_fraction(c) for c in coefs)
            value = bq.exact_values(coefs)[2][7]
            self.assertEqual(value, b2 + a1 * (b1 + a1 * b0) + a2 * b0)
            tie = b2 + a2 * b0
            self.assertNotEqual(value, tie)
            self.assertEqual(Fraction(double_of(value)), tie)
            got, want = bq.stored(coefs)[word(7, 2)], bq.exact(coefs)[word(7, 2)]
            self.assertEqual(got, coefs[2])
            self.assertEqual(want, coefs[2] + 1)
            self.assertTrue(bq.is_stable(coefs))

    def test_tie_sets_round_to_even(self):
        seen = set()
        for coefs in BY_CLASS['tie']:
            b0, b1, _, a1, _ = (as_fraction(c) for c in coefs)
            total = b1 + a1 * b0
            low = coefs[1] & 0x7FFF
            lo, hi = as_fraction(low), (as_fraction(low + 1) if low + 1 < 0x7C00 else Fraction(65536))
            self.assertEqual(abs(total), (lo + hi) / 2)
            want = (low if low % 2 == 0 else low + 1) | (coefs[1] & bq.NEG)
            self.assertEqual(bq.stored(coefs)[W71], want)
            seen.add(want & 0x7FFF)
        # A tie that stays 0, subnormal results, the step to the first normal number, and the one to infinity.
        self.assertTrue({0, 2, 0x0400, bq.INF} <= seen)

    def test_f32_tie_sets_are_wrong_in_any_float32_evaluation(self):
        for coefs in BY_CLASS['f32_tie']:
            got, single = bq.stored(coefs)[W71], bq.float32_row1(coefs)
            self.assertEqual(got, bq.exact(coefs)[W71])
            if bq.is_finite(single):
                self.assertEqual(abs((single & 0x7FFF) - (got & 0x7FFF)), 1)
            else:
                self.assertEqual(got & 0x7FFF, bq.MAX)
        self.assertEqual(len({bq.stored(c)[W71] & 0x7C00 for c in BY_CLASS['f32_tie']}), 10)

    def test_dyadic_sets_are_exact_in_float32(self):
        for coefs in BY_CLASS['dyadic']:
            self.assertLess(bq.magnitude_bound(coefs), 1 << 16)
            for row in bq.exact_values(coefs):
                for q in row:
                    self.assertEqual((q * 256).denominator, 1)

    def test_stable_classes_are_stable(self):
        for name in ('stable', 'near_unstable', 'double_rule'):
            self.assertTrue(all(bq.is_stable(c) for c in BY_CLASS[name]), name)
        radii = [math.sqrt(-bq.value(c[4])) for c in BY_CLASS['near_unstable']]
        self.assertGreater(max(radii), 1 - 2.0 ** -9)
        self.assertLess(min(radii), 0.88)

    def test_suite_sets_are_the_biquadf16_patterns(self):
        self.assertEqual(BY_CLASS['suite'][0], (0x251F, 0xA588, 0x251F, 0x3EFA, 0xBA7B))
        self.assertEqual(len(BY_CLASS['suite']), 3 + 138)

    def test_cancellation_sets_cancel(self):
        zeros = [c for c in BY_CLASS['cancellation'] if bq.exact_values(c)[7][11] == 0 and c[4] != 0]
        self.assertEqual(len(zeros), 8)
        for coefs in zeros:
            self.assertEqual(bq.stored(coefs)[word(11, 7)], 0)

    def test_extreme_and_subnormal_sets_reach_the_ends(self):
        words = {w for c in BY_CLASS['extreme'] for w in bq.stored(c)}
        self.assertTrue({bq.INF, bq.NEG | bq.INF, bq.MAX, bq.NEG | bq.MAX, bq.MIN, bq.NEG | bq.MIN} <= words)
        self.assertFalse(any(bq.is_nan(w) for w in words))
        words = {w & 0x7FFF for c in BY_CLASS['subnormal'] for w in bq.stored(c)}
        self.assertTrue(any(0 < w < 0x0400 for w in words))

    def test_nonfinite_sets_store_every_class(self):
        words = [w for c in BY_CLASS['nonfinite'] for w in bq.stored(c)]
        self.assertTrue({bq.INF, bq.NEG | bq.INF, bq.QNAN} <= set(words))
        self.assertTrue(all(w == bq.QNAN for w in words if bq.is_nan(w)))

    def test_misclassified_set_is_refused(self):
        saved = bq.classes
        try:
            for name, members, agrees in (('bad', [(bq.INF, 0, 0, 0, 0)], True), ('bad', [(0, 0, 0, 0, 0)], None),
                                          ('bad', [(0, 0, 0, 0, 0)], False), ('bad', [], True),
                                          ('bad', BY_CLASS['double_rule'][:1], True),
                                          ('bad', [(0, 0, 0, 0)], True), ('bad', [(0, 0, 0, 0, 0x10000)], True),
                                          ('dyadic', [(bq.MAX,) * 5], True), ('f32_tie', BY_CLASS['tie'][:1], True)):
                bq.classes = lambda extra=(name, members, agrees): (extra,)
                with self.assertRaises(ValueError):
                    bq.plan()
        finally:
            bq.classes = saved


class Plan(unittest.TestCase):
    def test_calls_cover_the_sets_in_order(self):
        position = 0
        for first, stages in CALLS:
            self.assertEqual(first, position)
            self.assertLessEqual(stages, bq.MAX_STAGES)
            position += stages
        self.assertEqual(position, len(SETS))
        self.assertEqual({stages for _, stages in CALLS}, {0, 1, 2, 3, 4})
        self.assertEqual(bq.calls_for(10, 12), [(10, 1), (11, 2), (13, 0), (13, 3), (16, 4), (20, 1), (21, 1)])
        self.assertEqual(bq.calls_for(0, 0), [])

    def test_calls_do_not_mix_classes(self):
        for first, stages in CALLS:
            self.assertEqual(len({SETS[first + s][0] for s in range(stages)}), 1 if stages else 0)

    def test_header(self):
        text = bq.header(SETS, CALLS)
        self.assertIn(f'#define BQI_SETS {len(SETS)}U\n', text)
        self.assertIn('#define BQI_MAX_STAGES 4U\n#define BQI_WORDS 96U\n#define BQI_ROWS 8U\n', text)
        self.assertIn(f'static const uint16_t BQI_IN[{len(SETS)}][5] = {{\n    {{0x251FU, 0xA588U, 0x251FU, 0x3EFAU, '
                      '0xBA7BU},\n', text)
        self.assertIn(f'static const uint16_t BQI_WANT[{len(SETS)}][96] = {{\n', text)
        self.assertIn(f'static const bqi_call_t BQI_CALLS[{len(CALLS)}] = {{\n    {{0, 1}},\n    {{1, 2}},\n'
                      '    {3, 0},\n', text)
        self.assertIn('"suite", "stable", "near_unstable", "bits", "dyadic", "tie", "f32_tie", "double_rule"', text)
        self.assertEqual(text.count('0x7E00U'), sum(bq.stored(c).count(bq.QNAN) for _, c in SETS)
                         + sum(c.count(bq.QNAN) for _, c in SETS))


class Control(unittest.TestCase):
    def test_upstream_log_is_accepted(self):
        self.assertIsNone(bq.control_verdict(upstream_log(), SETS))
        self.assertIsNone(bq.control_verdict(upstream_log(extra=[('stable', 141), ('bits', 333)]), SETS))
        log = upstream_log().replace(log_line('f32_tie', 513), log_line('f32_tie', 513, 'class'))
        self.assertIn('set=513 class:', log)
        self.assertIsNone(bq.control_verdict(log, SETS))

    def test_other_logs_are_refused(self):
        tie = next(n for n, (index, _) in enumerate(SETS) if NAMES[index] == 'f32_tie')
        dyadic = next(n for n, (index, _) in enumerate(SETS) if NAMES[index] == 'dyadic')
        for log, reason in (
                (f'PASS: {len(SETS)} biquad DF1 f16 init coefficient sets (strict)\n', 'reported PASS'),
                (upstream_log() + 'PASS: late\n', 'reported PASS'),
                (upstream_log(drop=[('f32_tie', tie)]), '1 of 120 f32_tie sets did not fail'),
                (upstream_log(extra=[('dyadic', dyadic)]), 'dyadic sets failed'),
                (upstream_log(extra=[('stable', 5)]), 'not in the plan'),
                (upstream_log(extra=[('stable', 9999)]), 'not in the plan'),
                (upstream_log() + log_line('stable', 141, 'guard') + '\n', 'unexpected checks failed'),
                (upstream_log() + f'FAIL: {bq.FUNCTION} call=3 first=3 stages=0 guard: a write\n', 'expected one'),
                (upstream_log() + 'FAIL: HardFault in x (strict)\n', 'expected one summary'),
                (upstream_log(summary='FAIL: something else'), 'expected one summary'),
                (upstream_log(summary=f'FAIL: {bq.FUNCTION} 3 of {len(SETS)} sets, 3 words, largest distance 1'),
                 'does not count'),
                (upstream_log(summary=f'FAIL: {bq.FUNCTION} 120 of 777 sets, 3 words, largest distance 1'),
                 'does not count'),
                ('', 'f32_tie sets did not fail')):
            with self.subTest(reason=reason):
                verdict = bq.control_verdict(log, SETS)
                self.assertIsNotNone(verdict)
                self.assertIn(reason, verdict)

    def test_failures_parses_set_lines(self):
        found, other = bq.failures(log_line('tie', 7) + '\n' + log_line('bits', 9, 'class') + '\nFAIL: other\nnoise\n')
        self.assertEqual(found, {'coef': {('tie', 7)}, 'class': {('bits', 9)}})
        self.assertEqual(other, ['FAIL: other'])


if __name__ == '__main__':
    unittest.main()
