#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the control verdict of run_mve_cmplx_mag_f16_small.py:
python3 -m unittest Testing/Regression/test_run_mve_cmplx_mag_f16_small.py"""
from fractions import Fraction
import functools
import math
from pathlib import Path
import random
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_mve_cmplx_mag_f16_small as cm  # noqa: E402

TEST_C = (HERE / 'mve_cmplx_mag_f16_small.c').read_text()
ARM_SUITE_CPP = (HERE.parent / 'Source/Tests/ComplexTestsF16.cpp').read_text()
ONE = 0x3C00


@functools.lru_cache(maxsize=None)
def sweep(k):
    """The intervals of every input of sweep k."""
    return cm.sweep_intervals(cm.SWEEPS[k][1])


def value(bits):
    return cm.f16_from_bits(bits)


def relative_error(a, b):
    """Arm's assert_relative_error."""
    return abs(a - b) / ((abs(a) + abs(b)) / 2)


class Rounding(unittest.TestCase):
    def test_round_f16_matches_the_float16_type(self):
        rng = random.Random(3)
        values = [rng.uniform(0.0, 4.0) for _ in range(500)] + [rng.uniform(0.0, 1e-4) for _ in range(500)]
        values += [2049.0, 2051.0, 65519.0, 2.0 ** -24, 2.0 ** -14, 1.0]
        for v in values:
            self.assertEqual(cm.round_f16(Fraction(v)), cm.f16_bits(v), v)

    def test_ties_go_to_even_and_the_range_ends_at_65520(self):
        self.assertEqual(cm.round_f16(Fraction(2049)), cm.f16_bits(2048.0))
        self.assertEqual(cm.round_f16(Fraction(2051)), cm.f16_bits(2052.0))
        self.assertEqual(cm.round_f16(Fraction(65520) - Fraction(1, 1000)), cm.MAX_FINITE)
        self.assertEqual(cm.round_f16(Fraction(65520)), cm.INFINITY)
        # Half the smallest subnormal is a tie that rounds to zero.
        self.assertEqual(cm.round_f16(Fraction(1, 2 ** 25)), 0)
        self.assertEqual(cm.round_f16(Fraction(1, 2 ** 25) + Fraction(1, 2 ** 40)), 1)
        self.assertEqual(cm.round_f16(Fraction(3, 2 ** 25)), 2)


class Model(unittest.TestCase):
    def test_sum_of_squares_in_every_rounding_order(self):
        self.assertEqual(cm.sums(ONE, 0), [ONE])
        self.assertEqual(cm.sums(ONE | 0x8000, 0x8000), [ONE])
        self.assertEqual(cm.sums(0, 0), [0])
        # 3e-4 squared is 1.5 units of the smallest subnormal: two after rounding.
        self.assertEqual(cm.sums(0x0CE7, 0), [0x0002])
        for re_bits, im_bits in ((0x0CE7, 0x0C00), (0x1400, 0x1800), (0x2ABC, 0x2DEF), (0x3555, 0x3AAA)):
            found = cm.sums(re_bits, im_bits)
            exact = cm.exact(re_bits) ** 2 + cm.exact(im_bits) ** 2
            self.assertIn(cm.round_f16(exact), found)
            self.assertLessEqual(found[-1] - found[0], 2)

    def test_an_overflowing_sum_needs_plus_infinity(self):
        self.assertEqual(cm.sums(0x5C00, 0), [cm.INFINITY])          # 256 squared is 65536
        self.assertEqual(cm.intervals(0x5C00, 0), [(cm.INFINITY, cm.INFINITY)])
        self.assertEqual(cm.intervals(0xFBFF, 0x7BFF), [(cm.INFINITY, cm.INFINITY)])
        self.assertEqual(cm.intervals(0x5A80, 0x5A80), [(cm.INFINITY, cm.INFINITY)])   # 208 squared, twice
        self.assertNotIn(cm.INFINITY, cm.sums(0x5BFF, 0))
        # 180.875 twice stays in the range, 181 twice does not.
        self.assertEqual(cm.sums(0x59A7, 0x59A7), [0x7BFD])
        self.assertEqual(cm.sums(0x59A8, 0x59A8), [cm.INFINITY])
        for v in (cm.INFINITY - 1, cm.INFINITY + 1, 0x7E00):
            self.assertFalse(cm.accepted(cm.intervals(0x5C00, 0), v), hex(v))
        self.assertEqual(cm.interval(cm.INFINITY), (cm.INFINITY, cm.INFINITY))

    def test_a_sum_at_the_end_of_the_range_may_round_either_way(self):
        # Rounding the larger square first gives 65504, the exact sum rounds to +inf.
        found = cm.intervals(0x5BD9, 0x522F)
        self.assertEqual(cm.sums(0x5BD9, 0x522F), [0x7BFF, cm.INFINITY])
        self.assertEqual(found[-1], (cm.INFINITY, cm.INFINITY))
        self.assertEqual(len(found), 2)
        self.assertTrue(cm.accepted(found, found[0][1]) and cm.accepted(found, cm.INFINITY))
        self.assertFalse(cm.accepted(found, found[0][1] + 1))

    def test_an_infinite_or_nan_input_has_no_intervals(self):
        for special in (0x7C00, 0xFC00, 0x7E00, 0xFFFF):
            self.assertIsNone(cm.intervals(special, 0))
            self.assertIsNone(cm.intervals(0x3C00, special))

    def test_an_interval_is_the_relative_error_of_arms_suite(self):
        self.assertEqual(float(re.search(r'#define REL_ERROR \((.*?)\)', ARM_SUITE_CPP).group(1)), float(cm.REL))
        self.assertIn('ASSERT_REL_ERROR(output,ref,REL_ERROR);', ARM_SUITE_CPP)
        rng = random.Random(5)
        sums = [0x0001, 0x0002, 0x0003, 0x03FF, 0x0400, 0x3C00, 0x7BFF]
        sums += [rng.randrange(0x0001, 0x7C00) for _ in range(60)]
        for s in sums:
            low, high = cm.interval(s)
            root = math.sqrt(value(s))
            self.assertLessEqual(relative_error(value(low), root), cm.REL, hex(s))
            self.assertLessEqual(relative_error(value(high), root), cm.REL, hex(s))
            self.assertGreater(relative_error(value(low - 1), root), cm.REL, hex(s))
            if high < cm.MAX_FINITE:
                self.assertGreater(relative_error(value(high + 1), root), cm.REL, hex(s))
        self.assertEqual(cm.interval(0x0000), (0, 0))

    def test_every_accepted_value_is_within_the_error_of_one_root(self):
        rng = random.Random(7)
        pairs = [(0x0A00, 0x0A00), (0x0801, 0x0801), (0x0CE7, 0x0C00), (0x1400, 0x1800), (0x3C00, 0x3C00)]
        pairs += [(rng.randrange(0x0800, 0x2400), rng.randrange(0x0800, 0x2400)) for _ in range(40)]
        for pair in pairs:
            found = cm.intervals(*pair)
            roots = [math.sqrt(value(s)) for s in cm.sums(*pair)]
            self.assertEqual(found, sorted(found))
            self.assertTrue(all(a[1] + 1 < b[0] for a, b in zip(found, found[1:])), pair)
            low, high = found[0][0], found[-1][1]
            for v in range(max(low - 3, 0), high + 4):
                within = any(r == 0 and v == 0 or r and relative_error(value(v), r) <= cm.REL for r in roots)
                self.assertEqual(cm.accepted(found, v), within, (pair, hex(v)))

    def test_a_value_between_two_roots_is_refused(self):
        # Two squares of 0.56 units of the smallest subnormal: the sum is one unit or two, by the rounding order.
        pair = (0x0A00, 0x0A00)
        self.assertEqual(cm.sums(*pair), [0x0001, 0x0002])
        found = cm.intervals(*pair)
        self.assertEqual(found, [(0x0B89, 0x0C3F), (0x0D54, 0x0E01)])
        # 0x0CC0 is 17 % from either root.
        roots = [math.sqrt(value(s)) for s in cm.sums(*pair)]
        self.assertTrue(all(relative_error(value(0x0CC0), r) > 0.17 for r in roots))
        self.assertFalse(cm.accepted(found, 0x0CC0))
        for low, high in found:
            self.assertTrue(cm.accepted(found, low) and cm.accepted(found, high))
            self.assertFalse(cm.accepted(found, low - 1) or cm.accepted(found, high + 1))
        for v in range(0x0C40, 0x0D54):
            self.assertFalse(cm.accepted(found, v), hex(v))
        # A sum of zero or of one unit: zero, or the root of the unit, and nothing between.
        self.assertEqual(cm.intervals(0x0801, 0x0801), [(0, 0), (0x0B89, 0x0C3F)])
        self.assertFalse(cm.accepted(cm.intervals(0x0801, 0x0801), 0x0001))
        self.assertFalse(cm.accepted(cm.intervals(0x0801, 0x0801), 0x0B88))

    def test_intervals_that_meet_are_joined(self):
        # Normal sums one unit apart: their intervals overlap.
        self.assertEqual(len(cm.sums(0x2ABC, 0x2DEF)), 2)
        self.assertEqual(len(cm.intervals(0x2ABC, 0x2DEF)), 1)
        low, high = cm.intervals(0x2ABC, 0x2DEF)[0]
        ends = [cm.interval(s) for s in cm.sums(0x2ABC, 0x2DEF)]
        self.assertEqual((low, high), (ends[0][0], ends[-1][1]))

    def test_a_zero_sum_needs_a_zero(self):
        self.assertEqual(cm.intervals(0, 0), [(0, 0)])
        self.assertEqual(cm.intervals(0x8000, 0), [(0, 0)])
        # A square under half the smallest subnormal rounds to zero.
        self.assertEqual(cm.intervals(0x09A8, 0), [(0, 0)])
        self.assertGreater(cm.intervals(0x09A9, 0)[0][0], 0)

    def test_the_defect_range_expects_the_magnitude(self):
        # Upstream returned +inf from 3.0e-4 and 0 from 2.07e-3 to 3.73e-3.
        for bits in (0x0CE7, 0x1000, 0x1400, 0x183B, 0x1BA3):
            (low, high), = cm.intervals(bits, 0)
            root = math.sqrt(value(cm.sums(bits, 0)[0]))
            self.assertTrue(0 < value(low) <= root <= value(high) < 2 * value(bits), hex(bits))
        # From 2^-7 the sum of squares is normal and the interval holds the magnitude itself.
        for bits in (0x2000, 0x2001, 0x3C00, 0x5BFF):
            (low, high), = cm.intervals(bits, 0)
            self.assertTrue(low < bits < high, hex(bits))


class CasePlan(unittest.TestCase):
    PLAN = cm.cases()

    def test_cases(self):
        self.assertEqual(len(self.PLAN), 28)
        self.assertEqual(self.PLAN[0][0], 'edges')
        self.assertEqual(len(self.PLAN[0][1]) % cm.LANES, 0)
        sizes = [len(pairs) for _, pairs in self.PLAN[1:]]
        self.assertEqual(sorted(sizes), sorted(cm.SIZES + [n for n in cm.SIZES if n]))
        self.assertTrue({n % cm.LANES for n in cm.SIZES} >= set(range(cm.LANES)))
        self.assertTrue(all(cm.intervals(*pair) for _, pairs in self.PLAN for pair in pairs))

    def test_edges_cover_the_defect_and_both_parts(self):
        pairs = set(cm.edges())
        for bits in (0x0000, 0x0001, 0x09A9, 0x0CE7, 0x183B, 0x1BA3, 0x1BA4, 0x2000, 0x3C00, 0x5BFF, 0x5C00, 0x7BFF):
            self.assertIn((bits, 0), pairs)
        # Sums beyond the float16 range, and one that is beyond it in one rounding order only.
        self.assertTrue(any(cm.sums(*p) == [cm.INFINITY] for p in pairs))
        self.assertIn((0x59A7, 0x59A7), pairs)
        self.assertIn((0x5BD9, 0x522F), pairs)
        self.assertTrue(any(a == 0 and b for a, b in pairs))
        self.assertTrue(any(a & 0x7FFF and b & 0x7FFF for a, b in pairs))
        self.assertTrue(any(a & 0x8000 or b & 0x8000 for a, b in pairs))
        # Subnormal and normal sums of squares.
        kinds = {cm.sums(*p)[0] < 0x0400 for p in pairs}
        self.assertEqual(kinds, {True, False})
        # One interval and two.
        self.assertEqual({len(cm.intervals(*p)) for p in pairs}, {1, 2})
        self.assertIn((0x0A00, 0x0A00), pairs)

    def test_sweeps_hold_every_finite_magnitude(self):
        zero, equal = (cm.sweep_limit(imaginary) for _, imaginary in cm.SWEEPS)
        self.assertEqual((zero, equal), (cm.INFINITY, cm.INFINITY))
        self.assertEqual(sweep(0)[0x5C00:], [[(cm.INFINITY, cm.INFINITY)]] * (cm.INFINITY - 0x5C00))
        self.assertEqual(sweep(1)[0x59A8], [(cm.INFINITY, cm.INFINITY)])
        self.assertNotIn((cm.INFINITY, cm.INFINITY), sweep(1)[0x59A7])
        self.assertEqual(cm.pass_line(28, 2 * (zero + equal), 'helium'),
                         'PASS: 28 complex magnitude cases, 126976 sweep inputs (helium)')

    def test_sweeps_hold_inputs_with_two_intervals(self):
        equal = sweep(1)
        self.assertEqual(equal[0x0A00], [(0x0B89, 0x0C3F), (0x0D54, 0x0E01)])
        self.assertEqual(sum(len(found) == 2 for found in equal), 959)
        self.assertTrue(all(1 <= len(found) <= 2 for found in equal))
        self.assertTrue(all(len(found) == 1 for found in sweep(0)))

    def test_header(self):
        sweeps = [[[(0, 0)], [(1, 2)]], [[(3, 4), (7, 9)], [(5, 6)], [(8, 8), (10, 11), (13, 13)]]]
        text = cm.header(self.PLAN, sweeps)
        total = sum(len(pairs) for _, pairs in self.PLAN)
        self.assertIn('#define CM16_CASE_COUNT 28U', text)
        self.assertIn('#define CM16_SWEEP_COUNT 2U', text)
        self.assertIn(f'static const uint16_t CM16_IN[{2 * total}]', text)
        self.assertIn(f'static const cm16_bounds_t CM16_EXPECTED[{total}]', text)
        self.assertIn('static const cm16_bounds_t CM16_SWEEP_0[2] = {\n    {0x0000U, 0x0000U}, {0x0001U, 0x0002U}\n};',
                      text)
        # A table without further intervals gets one unused entry: C has no empty array.
        self.assertIn('static const cm16_extra_t CM16_SWEEP_0_EXTRA[1] = {\n    {0U, 0U, 0U}\n};', text)
        self.assertIn('static const cm16_bounds_t CM16_SWEEP_1[3] = {\n'
                      '    {0x0003U, 0x0004U}, {0x0005U, 0x0006U}, {0x0008U, 0x0008U}\n};', text)
        self.assertIn('static const cm16_extra_t CM16_SWEEP_1_EXTRA[3] = {\n'
                      '    {0U, 0x0007U, 0x0009U}, {2U, 0x000AU, 0x000BU}, {2U, 0x000DU, 0x000DU}\n};', text)
        extras = sum(len(cm.intervals(*p)) - 1 for _, pairs in self.PLAN for p in pairs)
        self.assertGreater(extras, 0)
        self.assertIn(f'    {{CM16_EXPECTED, CM16_EXPECTED_EXTRA, {total}U, {extras}U}},\n'
                      '    {CM16_SWEEP_0, CM16_SWEEP_0_EXTRA, 2U, 0U},\n'
                      '    {CM16_SWEEP_1, CM16_SWEEP_1_EXTRA, 3U, 3U}\n};', text)
        self.assertIn('{"n0a", ', text)
        self.assertIn('static const cm16_probe_t CM16_PROBES[', text)

    def test_probes_try_ends_neighbours_and_gaps(self):
        rows = [[(3, 4), (7, 9)], [(5, 6)], [(0, 0), (10, 11)]]
        tried = cm.probes([rows])
        verdicts = {(index, v): a for _, index, v, a in tried}
        self.assertEqual({k: verdicts[k] for k in ((0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 9), (0, 10))},
                         {(0, 2): 0, (0, 3): 1, (0, 4): 1, (0, 5): 0, (0, 6): 0, (0, 7): 1, (0, 9): 1, (0, 10): 0})
        self.assertEqual((verdicts[(2, 0)], verdicts[(2, 1)], verdicts[(2, 5)], verdicts[(2, 12)]), (1, 0, 0, 0))
        self.assertNotIn((2, -1), verdicts)
        self.assertTrue(all(a == int(cm.accepted(rows[index], v)) for _, index, v, a in tried))
        # The real tables: the gap of the reviewer's example is probed, and both verdicts occur in every table.
        tables = [[cm.intervals(*p) for _, pairs in self.PLAN for p in pairs]]
        tables += [sweep(k) for k in range(len(cm.SWEEPS))]
        tried = cm.probes(tables)
        self.assertEqual(len(tried), 108)
        for t in range(len(tables)):
            self.assertEqual({a for table, _, _, a in tried if table == t}, {0, 1})
        gaps = [(t, i, v) for t, i, v, a in tried
                if not a and len(tables[t][i]) == 2 and tables[t][i][0][1] < v < tables[t][i][1][0]]
        self.assertTrue(any(t == 0 for t, _, _ in gaps) and any(t == 2 for t, _, _ in gaps))
        self.assertIn('if (accepted(&CM16_TABLES[p->table], p->row, p->value) != (int)p->accepted) {', TEST_C)


class Control(unittest.TestCase):
    FAIL = 'FAIL: arm_cmplx_mag_f16 21 of 28 cases (68 elements), 17101 of 93008 sweep inputs'
    HELIUM = cm.pass_line(28, 93008, 'helium')
    SCALAR = cm.pass_line(28, 93008, 'scalar')

    def test_lines_are_the_ones_the_image_prints(self):
        self.assertIn('"FAIL: arm_cmplx_mag_f16 %u of %u cases (%u elements), %u of %u sweep inputs\\n"', TEST_C)
        self.assertIn('"PASS: %u complex magnitude cases, %u sweep inputs (" IMAGE ")\\n"', TEST_C)

    def test_helium_must_report_the_kernel_and_nothing_else(self):
        detail = '  edges [8] (0x0CE7, 0x0000): expected 0x0D54 to 0x0E01, got 0x7C00\n'
        self.assertIsNone(cm.control_verdict('helium', detail + self.FAIL + '\n', self.HELIUM))
        self.assertEqual(cm.control_verdict('helium', '', self.HELIUM), '0 summaries, expected one for arm_cmplx_mag_f16')
        self.assertEqual(cm.control_verdict('helium', self.HELIUM + '\n', self.HELIUM), 'reported PASS')
        self.assertEqual(cm.control_verdict('helium', self.FAIL + '\n' + self.HELIUM + '\n', self.HELIUM),
                         'reported PASS')
        self.assertIn('"FAIL: the check gives the wrong verdict on %u of %u probes\\n"', TEST_C)
        for stray in ('FAIL: target reported a HardFault', 'FAIL:', 'FAIL: arm_cmplx_mag_f16 21 of 28 cases',
                      'FAIL: the check gives the wrong verdict on 3 of 108 probes'):
            self.assertEqual(cm.control_verdict('helium', self.FAIL + '\n' + stray + '\n', self.HELIUM),
                             f'unexpected FAIL lines: {[stray]}')
        self.assertIsNotNone(cm.control_verdict('helium', self.FAIL + '\n' + self.FAIL + '\n', self.HELIUM))
        self.assertIsNotNone(cm.control_verdict('helium', self.FAIL.replace('arm_cmplx_mag_f16', 'other') + '\n',
                                                self.HELIUM))

    def test_helium_must_fail_in_the_cases_and_in_the_sweeps(self):
        for line in ('FAIL: arm_cmplx_mag_f16 0 of 28 cases (0 elements), 17101 of 93008 sweep inputs',
                     'FAIL: arm_cmplx_mag_f16 21 of 28 cases (68 elements), 0 of 93008 sweep inputs'):
            self.assertEqual(cm.control_verdict('helium', line + '\n', self.HELIUM),
                             'the cases or the sweeps did not fail')

    def test_scalar_must_pass(self):
        self.assertIsNone(cm.control_verdict('scalar', self.SCALAR + '\n', self.SCALAR))
        self.assertEqual(cm.control_verdict('scalar', self.FAIL + '\n', self.SCALAR), 'did not pass')
        self.assertEqual(cm.control_verdict('scalar', self.SCALAR + '\n' + self.FAIL + '\n', self.SCALAR),
                         'did not pass')
        self.assertEqual(cm.control_verdict('scalar', self.HELIUM + '\n', self.SCALAR), 'did not pass')
        self.assertEqual(cm.control_verdict('scalar', '', self.SCALAR), 'did not pass')

    def test_scalar_kernel_builds_as_variant_f(self):
        flags = cm.scalar_kernel_flags(['-mcpu=cortex-m55+nomve', '-mthumb', '-O3'])
        self.assertEqual(flags, ['-mcpu=cortex-m55', '-mthumb', '-O3', '-DARM_MATH_AUTOVECTORIZE'])


if __name__ == '__main__':
    unittest.main()
