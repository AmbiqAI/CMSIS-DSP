#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Q31 Clarke and Park case plan and reference, and for the ControllerClarkeParkQ31 patterns
PatternGeneration/ControllerClarkePark.py takes from it."""
import importlib.util
import itertools
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'PatternGeneration'))
import run_clarke_park_q31_saturation as runner  # noqa: E402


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

    def test_upstream_wrap_differs_where_a_product_overflows(self):
        mx, mn = runner.MAX, runner.MIN
        self.assertEqual(runner.clarke(0, mx), (0, mx))
        self.assertLess(runner.clarke(0, mx, narrow=runner.wrap)[1], 0)
        self.assertEqual(runner.park(mn, mn, mn, mn), (mx, 0))
        self.assertEqual(runner.park(mn, mn, mn, mn, narrow=runner.wrap), (mn, 0))
        self.assertEqual(runner.inv_park(mn, mn, mn, mn), (0, mx))
        self.assertEqual(runner.inv_park(mn, mn, mn, mn, narrow=runner.wrap), (0, mn))
        for a, b in itertools.product(runner.EDGES, repeat=2):
            self.assertEqual(runner.inv_clarke(a, b), runner.inv_clarke(a, b, narrow=runner.wrap))

    def test_events_are_noted(self):
        events = set()
        runner.park(runner.MIN, runner.MIN, runner.MIN, runner.MIN, note=events.add)
        self.assertEqual(events, {'park p1 overflows', 'park p2 overflows', 'park p3 overflows',
                                  'park p4 overflows', 'park first saturates'})

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'the pattern generator needs numpy')
    def test_patterns_are_the_generator_output(self):
        import ControllerClarkePark as suite
        folder = HERE.parent / 'Patterns/DSP/Controller'
        for name, files in suite.patterns().items():
            for file, text in files.items():
                self.assertEqual((folder / name / file).read_text(), text, file)


if __name__ == '__main__':
    unittest.main()
