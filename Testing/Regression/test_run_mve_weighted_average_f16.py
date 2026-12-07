#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the verdict of run_mve_weighted_average_f16.py:
python3 -m unittest Testing/Regression/test_run_mve_weighted_average_f16.py"""
from fractions import Fraction
from pathlib import Path
import random
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_mve_weighted_average_f16 as wa  # noqa: E402

TEST_C = (HERE / 'mve_weighted_average_f16.c').read_text()


class Rounding(unittest.TestCase):
    def test_round_f16_matches_the_float16_type(self):
        rng = random.Random(5)
        for _ in range(2000):
            v = Fraction(rng.randrange(-2048, 2049), rng.randrange(1, 513))
            self.assertEqual(wa.round_f16(v), wa.f16_bits(float(v)), v)

    def test_ties_go_to_even_and_the_sign_is_kept(self):
        self.assertEqual(wa.round_f16(Fraction(2049)), wa.f16_bits(2048.0))
        self.assertEqual(wa.round_f16(Fraction(-2051)), wa.f16_bits(-2052.0))
        self.assertEqual(wa.round_f16(Fraction(0)), 0)
        self.assertEqual(wa.round_f16(Fraction(1, 3)), wa.f16_bits(1 / 3))
        self.assertEqual(wa.round_f16(Fraction(-1, 3)), wa.f16_bits(-1 / 3))


class Model(unittest.TestCase):
    def test_expected_is_the_rounded_quotient(self):
        self.assertEqual(wa.expected([1, 2], [1, 1]), wa.f16_bits(1.5))
        self.assertEqual(wa.expected([1, -2, 2], [2, 1, 3]), wa.f16_bits(6 / 6))
        self.assertEqual(wa.expected([1, 0, 0], [1, 1, 1]), wa.f16_bits(1 / 3))

    def test_sums_must_be_exact_in_any_order(self):
        with self.assertRaises(ValueError):
            wa.exact_sums([1025, -1025], [1, 1], range(2))
        with self.assertRaises(ValueError):
            wa.exact_sums([1, 1], [1, 0], range(2))
        self.assertEqual(wa.exact_sums([1024, -1024], [1, 1], range(2)), (0, 2))

    def test_upstream_steps_by_four(self):
        values = list(range(1, 10))
        weights = [1] * 9
        # n = 9: one iteration over elements 0-7, then a tail of one element where the pointers stopped, 4.
        indices = list(range(8)) + [4]
        self.assertEqual(wa.upstream(values, weights),
                         wa.round_f16(Fraction(sum(values[i] for i in indices), len(indices))))
        self.assertEqual(wa.upstream(values[:7], weights[:7]), wa.expected(values[:7], weights[:7]))
        n = 16
        indices = list(range(8)) + list(range(4, 12))
        self.assertEqual(wa.upstream(list(range(n)), [1] * n),
                         wa.round_f16(Fraction(sum(indices), len(indices))))


class Plan(unittest.TestCase):
    def setUp(self):
        self.plan = wa.cases()

    def test_sizes_and_draws(self):
        sizes = {int(re.match(r'n(\d+)', name).group(1)) for name, _, _ in self.plan}
        self.assertEqual(sizes, set(wa.SIZES))
        self.assertEqual(len({name for name, _, _ in self.plan}), len(self.plan))
        for name, values, weights in self.plan:
            self.assertEqual(len(values), len(weights))
            self.assertEqual(len(values), int(re.match(r'n(\d+)', name).group(1)))
            wa.exact_sums(values, weights, range(len(values)))

    def test_upstream_fails_from_eight_only(self):
        wrong = [name for name, v, w in self.plan if wa.upstream(v, w) != wa.expected(v, w)]
        self.assertEqual(len(wrong), 52)
        self.assertTrue(all(int(re.match(r'n(\d+)', name).group(1)) > 8 for name in wrong))
        for name in ('n9a', 'n16a', 'n17a', 'n255a', 'n256a'):
            self.assertIn(name, wrong)

    def test_guard_values_would_change_every_result(self):
        for _, values, weights in self.plan:
            more = values + [wa.GUARD_VALUE]
            self.assertNotEqual(wa.round_f16(Fraction(sum(v * w for v, w in zip(more, weights + [wa.GUARD_WEIGHT])),
                                                      sum(weights) + wa.GUARD_WEIGHT)),
                                wa.expected(values, weights))

    def test_header(self):
        text = wa.header(self.plan)
        self.assertIn(f'#define WA16_CASE_COUNT {len(self.plan)}U', text)
        rows = re.findall(r'\{"(\w+)", (\d+)U, (\d+)U, 0x([0-9A-F]{4})U\}', text)
        self.assertEqual(len(rows), len(self.plan))
        values = [int(x, 16) for x in re.search(r'WA16_VALUES\[\d+\] = \{([^}]*)\}', text).group(1)
                  .replace('U', '').split(',')]
        for (name, offset, n, bits), (want, v, w) in zip(rows, self.plan):
            self.assertEqual(name, want)
            self.assertEqual(int(bits, 16), wa.expected(v, w))
            offset, n = int(offset), int(n)
            self.assertEqual(values[offset:offset + n], [wa.f16_bits(float(x)) for x in v])
            self.assertEqual(values[offset + n:offset + n + wa.GUARD], [wa.f16_bits(float(wa.GUARD_VALUE))] * wa.GUARD)


class Verdict(unittest.TestCase):
    def setUp(self):
        self.plan = wa.cases()
        self.n = len(self.plan)

    def test_lines_are_the_ones_the_image_prints(self):
        self.assertIn('printf("PASS: %u weighted average cases (" IMAGE ")\\n"', TEST_C)
        self.assertIn('printf("FAIL: arm_weighted_average_f16 %u of %u cases\\n"', TEST_C)

    def test_pass_needs_the_line_alone(self):
        for image in ('helium', 'scalar'):
            self.assertIsNone(wa.verdict(image, f'boot\n{wa.pass_line(self.n, image)}\r\n', self.plan, False))
            self.assertIsNotNone(wa.verdict(image, '', self.plan, False))
            self.assertIsNotNone(wa.verdict(image, wa.pass_line(self.n - 1, image), self.plan, False))
            self.assertIsNotNone(wa.verdict(image, f'{wa.pass_line(self.n, image)}\nFAIL: x', self.plan, False))
        self.assertIsNotNone(wa.verdict('helium', wa.pass_line(self.n, 'scalar'), self.plan, False))

    def test_control_needs_exactly_the_upstream_failures(self):
        line = wa.fail_line(52, self.n)
        self.assertIsNone(wa.verdict('helium', f'  case n9a: 0x0000, expected 0x3C00\n{line}\n', self.plan, True))
        self.assertIsNotNone(wa.verdict('helium', wa.fail_line(51, self.n), self.plan, True))
        self.assertIsNotNone(wa.verdict('helium', wa.pass_line(self.n, 'helium'), self.plan, True))
        self.assertIsNotNone(wa.verdict('helium', f'{line}\n{wa.pass_line(self.n, "helium")}', self.plan, True))
        self.assertIsNone(wa.verdict('scalar', wa.pass_line(self.n, 'scalar'), self.plan, True))
        self.assertIsNotNone(wa.verdict('scalar', line, self.plan, True))

    def test_scalar_kernel_builds_as_variant_f(self):
        flags = wa.scalar_kernel_flags(['-mcpu=cortex-m55+nomve', '-O3'])
        self.assertEqual(flags, ['-mcpu=cortex-m55', '-O3', '-DARM_MATH_AUTOVECTORIZE'])


if __name__ == '__main__':
    unittest.main()
