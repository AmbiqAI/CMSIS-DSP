#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Q31 sine/cosine regression model and case plan."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_sin_cos_q31 as regression  # noqa: E402


class SinCosQ31(unittest.TestCase):
    def test_table_and_difference_bounds(self):
        table = regression.table()
        self.assertEqual([i for i, x in enumerate(table) if x == regression.MIN], [384])
        self.assertEqual(max(abs(b - a) for a, b in zip(table, table[1:])), 26352928)

    def test_case_plan(self):
        table = regression.table()
        cases = regression.cases(table)
        self.assertEqual(cases, regression.cases(table))
        for boundary in (0, 1 << 30, 2 << 30, 3 << 30):
            for d in (-1, 0, 1):
                self.assertIn(regression.signed32(boundary + d), cases)
        for index in (383, 384):
            for fraction in (0, 1, regression.STEP - 1, *range(0, regression.STEP, regression.STEP // 256)):
                self.assertIn(regression.signed32(index * regression.STEP + fraction), cases)
        self.assertIn(regression.signed32(0xC0300000), cases)
        self.assertIn(regression.MAX, cases)

    def test_model_accuracy_affected_segments(self):
        table = regression.table()
        bound = (2 * math.pi / 512)**4 / 384 + 16 / 2**31
        for theta in regression.cases(table):
            index = (theta & 0xFFFFFFFF) >> 23
            if regression.MIN in table[index:index + 2]:
                cosine = regression.sin_cos(theta, table)[1] / 2**31
                self.assertLessEqual(abs(cosine - math.cos(theta * math.pi / 2**31)), bound)

    def test_verdict(self):
        passed = 'PASS: 4 sin_cos_q31 cases (helium)\n'
        overflow = 'FAIL: overflow theta=0xc0300000\nFAIL: 1 of 4 sin_cos_q31 cases (helium)\n'
        self.assertTrue(regression.verdict(passed, 0, 'helium', 4, False))
        self.assertFalse(regression.verdict(passed, 1, 'helium', 4, False))
        self.assertFalse(regression.verdict(overflow, 0, 'helium', 4, False))
        self.assertTrue(regression.verdict(overflow, 0, 'helium', 4, True))
        self.assertFalse(regression.verdict(overflow, 1, 'helium', 4, True))
        self.assertFalse(regression.verdict('FAIL: overflow theta=0xc0300000\n', 0, 'helium', 4, True))
        self.assertFalse(regression.verdict('FAIL: other theta=0\n', 0, 'helium', 4, True))
        self.assertFalse(regression.verdict(overflow + passed, 0, 'helium', 4, True))


if __name__ == '__main__':
    unittest.main()
