#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the control verdict of run_mve_cmplx_mag_f16_small.py:
python3 -m unittest Testing/Regression/test_run_mve_cmplx_mag_f16_small.py"""
from fractions import Fraction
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

    def test_an_overflowing_square_has_no_bounds(self):
        self.assertIsNone(cm.sums(0x5C00, 0))          # 256 squared is 65536
        self.assertIsNotNone(cm.sums(0x5BFF, 0))
        self.assertIsNone(cm.bounds(0x5C00, 0))
        self.assertIsNone(cm.bounds(0x5A80, 0x5A80))   # 208 squared, twice
        for special in (0x7C00, 0xFC00, 0x7E00, 0xFFFF):
            self.assertIsNone(cm.bounds(special, 0))
            self.assertIsNone(cm.bounds(0x3C00, special))

    def test_bounds_are_the_relative_error_of_arms_suite(self):
        self.assertEqual(float(re.search(r'#define REL_ERROR \((.*?)\)', ARM_SUITE_CPP).group(1)), float(cm.REL))
        self.assertIn('ASSERT_REL_ERROR(output,ref,REL_ERROR);', ARM_SUITE_CPP)
        rng = random.Random(5)
        pairs = [(0x3C00, 0), (0x0CE7, 0), (0x1BA4, 0), (0x2000, 0x2000), (0x4900, 0x3C00)]
        pairs += [(rng.randrange(0x0C00, 0x5000), rng.randrange(0x0C00, 0x5000)) for _ in range(40)]
        for pair in pairs:
            low, high = cm.bounds(*pair)
            candidates = [math.sqrt(value(s)) for s in cm.sums(*pair)]
            self.assertTrue(any(relative_error(value(low), c) <= cm.REL for c in candidates), pair)
            self.assertTrue(any(relative_error(value(high), c) <= cm.REL for c in candidates), pair)
            self.assertTrue(all(relative_error(value(low - 1), c) > cm.REL for c in candidates), pair)
            self.assertTrue(all(relative_error(value(high + 1), c) > cm.REL for c in candidates), pair)

    def test_a_zero_sum_needs_a_zero(self):
        self.assertEqual(cm.bounds(0, 0), (0, 0))
        self.assertEqual(cm.bounds(0x8000, 0), (0, 0))
        # A square under half the smallest subnormal rounds to zero.
        self.assertEqual(cm.bounds(0x09A8, 0), (0, 0))
        self.assertGreater(cm.bounds(0x09A9, 0)[0], 0)

    def test_the_defect_range_expects_the_magnitude(self):
        # Upstream returned +inf from 3.0e-4 and 0 from 2.07e-3 to 3.73e-3.
        for bits in (0x0CE7, 0x1000, 0x1400, 0x183B, 0x1BA3):
            low, high = cm.bounds(bits, 0)
            root = math.sqrt(value(cm.sums(bits, 0)[0]))
            self.assertTrue(0 < value(low) <= root <= value(high) < 2 * value(bits), hex(bits))
        # From 2^-7 the sum of squares is normal and the bounds hold the magnitude itself.
        for bits in (0x2000, 0x2001, 0x3C00, 0x5BFF):
            low, high = cm.bounds(bits, 0)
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
        self.assertTrue(all(cm.bounds(*pair) is not None for _, pairs in self.PLAN for pair in pairs))

    def test_edges_cover_the_defect_and_both_parts(self):
        pairs = set(cm.edges())
        for bits in (0x0000, 0x0001, 0x09A9, 0x0CE7, 0x183B, 0x1BA3, 0x1BA4, 0x2000, 0x3C00, 0x5BFF):
            self.assertIn((bits, 0), pairs)
        self.assertTrue(any(a == 0 and b for a, b in pairs))
        self.assertTrue(any(a & 0x7FFF and b & 0x7FFF for a, b in pairs))
        self.assertTrue(any(a & 0x8000 or b & 0x8000 for a, b in pairs))
        # Subnormal and normal sums of squares.
        kinds = {cm.sums(*p)[0] < 0x0400 for p in pairs}
        self.assertEqual(kinds, {True, False})

    def test_sweeps_end_where_the_square_overflows(self):
        zero, equal = (cm.sweep_limit(imaginary) for _, imaginary in cm.SWEEPS)
        self.assertEqual(zero, 0x5C00)
        self.assertIsNotNone(cm.sums(equal - 1, equal - 1))
        self.assertIsNone(cm.sums(equal, equal))
        self.assertEqual(cm.pass_line(28, 2 * (zero + equal), 'helium'),
                         'PASS: 28 complex magnitude cases, 93008 sweep inputs (helium)')

    def test_header(self):
        sweeps = [[(0, 0), (1, 2)], [(3, 4)]]
        text = cm.header(self.PLAN, sweeps)
        total = sum(len(pairs) for _, pairs in self.PLAN)
        self.assertIn('#define CM16_CASE_COUNT 28U', text)
        self.assertIn('#define CM16_SWEEP_COUNT 2U', text)
        self.assertIn(f'static const uint16_t CM16_IN[{2 * total}]', text)
        self.assertIn(f'static const cm16_bounds_t CM16_EXPECTED[{total}]', text)
        self.assertIn('static const cm16_bounds_t CM16_SWEEP_0[2] = {\n    {0x0000U, 0x0000U}, {0x0001U, 0x0002U}\n};',
                      text)
        self.assertIn('static const uint32_t CM16_SWEEP_N[] = {2U, 1U};', text)
        self.assertIn('{"n0a", ', text)


class Control(unittest.TestCase):
    FAIL = 'FAIL: arm_cmplx_mag_f16 18 of 28 cases (69 elements), 17101 of 93008 sweep inputs'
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
        for stray in ('FAIL: target reported a HardFault', 'FAIL:', 'FAIL: arm_cmplx_mag_f16 18 of 28 cases'):
            self.assertEqual(cm.control_verdict('helium', self.FAIL + '\n' + stray + '\n', self.HELIUM),
                             f'unexpected FAIL lines: {[stray]}')
        self.assertIsNotNone(cm.control_verdict('helium', self.FAIL + '\n' + self.FAIL + '\n', self.HELIUM))
        self.assertIsNotNone(cm.control_verdict('helium', self.FAIL.replace('arm_cmplx_mag_f16', 'other') + '\n',
                                                self.HELIUM))

    def test_helium_must_fail_in_the_cases_and_in_the_sweeps(self):
        for line in ('FAIL: arm_cmplx_mag_f16 0 of 28 cases (0 elements), 17101 of 93008 sweep inputs',
                     'FAIL: arm_cmplx_mag_f16 18 of 28 cases (69 elements), 0 of 93008 sweep inputs'):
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
