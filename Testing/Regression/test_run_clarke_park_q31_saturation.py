#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Q31 Clarke and Park case plan and reference."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_clarke_park_q31_saturation as runner


class Saturation(unittest.TestCase):
    def test_examples(self):
        r = runner.reference(0, runner.MAX, 0, 0)
        self.assertEqual(r[:2], (0, runner.MAX))
        r = runner.reference(runner.MIN, 0, 0, runner.MIN)
        self.assertEqual(r[4:], (runner.MAX, 0, runner.MAX, 0))
        self.assertEqual(runner.reference(0, 0, 0, 0), (0,) * 8)

    def test_boundaries_and_grid(self):
        positive, negative = runner.POS_WRAP, runner.NEG_WRAP
        product = lambda b: (b * runner.COEFF) >> 30
        self.assertLessEqual(product(positive - 1), runner.MAX)
        self.assertGreater(product(positive), runner.MAX)
        self.assertGreaterEqual(product(negative + 1), runner.MIN)
        self.assertLess(product(negative), runner.MIN)
        vectors = runner.cases()
        self.assertEqual(vectors[:len(runner.EDGES) ** 4], list(itertools.product(runner.EDGES, repeat=4)))
        for boundary in (positive, negative):
            for b in (boundary - 1, boundary, boundary + 1):
                self.assertIn((0, b, 0, 0), vectors)
        self.assertEqual(vectors, runner.cases())

    def test_verdict(self):
        expected = 'PASS: 1 Q31 Clarke and Park cases'
        failure = 'FAIL: arm_clarke_q31 case 0:\nFAIL: arm_park_q31 case 0:\nFAIL: arm_inv_park_q31 case 0:\n'
        self.assertTrue(runner.verdict(expected, 0, False, expected))
        self.assertFalse(runner.verdict('FAIL: HardFault\n' + expected, 0, False, expected))
        self.assertTrue(runner.verdict(failure, 0, True, expected))
        self.assertFalse(runner.verdict('FAIL: HardFault', 0, True, expected))
        self.assertFalse(runner.verdict(failure + 'FAIL: HardFault', 0, True, expected))
        self.assertFalse(runner.verdict(failure + 'FAIL: arm_inv_clarke_q31', 0, True, expected))
        self.assertFalse(runner.verdict(failure, 1, True, expected))


if __name__ == '__main__':
    unittest.main()
