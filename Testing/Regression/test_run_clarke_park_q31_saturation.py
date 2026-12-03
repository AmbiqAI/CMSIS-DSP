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
            self.assertEqual(runner.inv_clarke(a, b), runner.inv_clarke(a, b, narrow=runner.clip))

    def test_cancellation(self):
        # The review case of #160: product2 leaves the q31 range and product1 brings the sum back into it.
        self.assertEqual(runner.clarke(-(1 << 30), runner.MAX), (-(1 << 30), 1859775391))
        self.assertEqual(runner.clarke(-(1 << 30), runner.MAX, narrow=runner.clip)[1], 1527558516)
        self.assertEqual(runner.clarke(-(1 << 30), runner.MAX, narrow=runner.wrap)[1], runner.MIN)
        self.assertEqual(runner.CANCELLATION[0], (-(1 << 30), runner.MAX, 0, 0))

    def test_a_product_overflows_and_the_sum_fits(self):
        # One case per output whose products can leave the q31 range; inverse Clarke's cannot.
        mx, mn = runner.MAX, runner.MIN
        outputs = (('clarke', 1, 'clarke sum'), ('park', 0, 'park first'), ('park', 1, 'park second'),
                   ('inv_park', 0, 'inv_park first'), ('inv_park', 1, 'inv_park second'))
        for case, (name, k, tag) in zip(runner.CANCELLATION, outputs):
            with self.subTest(name=name, output=k):
                f = getattr(runner, name)
                args = case[:2] if name == 'clarke' else case
                events = set()
                value = f(*args, note=events.add)[k]
                self.assertNotIn(tag + ' saturates', events)
                self.assertTrue(any(e.startswith(name + ' p') for e in events), events)
                self.assertTrue(mn <= value <= mx)
                self.assertNotEqual(value, f(*args, narrow=runner.clip)[k])
                self.assertNotEqual(value, f(*args, narrow=runner.wrap)[k])
                self.assertIn(case, runner.cases())

    def test_the_sum_overflows(self):
        mx, mn = runner.MAX, runner.MIN
        # A product overflows and so does the sum: every model saturates.
        for narrow in (runner.keep, runner.clip):
            self.assertEqual(runner.clarke(mn, mn, narrow=narrow), (mn, mn))
            self.assertEqual(runner.park(mn, mn, mn, mn, narrow=narrow), (mx, 0))
            self.assertEqual(runner.inv_park(mn, mn, mn, mn, narrow=narrow), (0, mx))
        # No product overflows and the sum does.
        b = runner.POS_WRAP - 1
        self.assertEqual(runner.clarke(mx, b), (mx, mx))
        self.assertEqual(runner.inv_clarke(mx, mn), (mx, mn))
        self.assertEqual(runner.inv_clarke(mn, mx), (mn, mx))
        self.assertEqual(runner.park(mx, mx, mx, mx), (mx, 0))
        self.assertEqual(runner.park(mx, mn, mx, mx), (-1, mn))
        self.assertEqual(runner.inv_park(mx, mn, mx, mx), (mx, -1))
        self.assertEqual(runner.inv_park(mx, mx, mx, mx), (0, mx))
        for f, case in ((runner.clarke, (mx, b)), (runner.inv_clarke, (mx, mn)), (runner.inv_clarke, (mn, mx)),
                        (runner.park, (mx, mx, mx, mx)), (runner.park, (mx, mn, mx, mx)),
                        (runner.inv_park, (mx, mn, mx, mx)), (runner.inv_park, (mx, mx, mx, mx))):
            events = set()
            f(*case, note=events.add)
            self.assertTrue(events and all(e.endswith('saturates') for e in events), events)
            self.assertEqual(f(*case), f(*case, narrow=runner.wrap))
            self.assertEqual(f(*case), f(*case, narrow=runner.clip))

    def test_bit_identical_where_no_product_overflows(self):
        # Where no product of a transform leaves the q31 range, saturating the 64-bit sum once gives the bits of
        # the upstream header (wrap, then __QADD/__QSUB) and of per-product saturation.
        transforms = (('clarke', 2), ('inv_clarke', 2), ('park', 4), ('inv_park', 4))
        checked = {name: 0 for name, _ in transforms}
        for case in runner.cases():
            for name, arity in transforms:
                f, args, events = getattr(runner, name), case[:arity], set()
                value = f(*args, note=events.add)
                if any(e.endswith('overflows') for e in events):
                    continue
                checked[name] += 1
                self.assertEqual(value, f(*args, narrow=runner.wrap), (name, args))
                self.assertEqual(value, f(*args, narrow=runner.clip), (name, args))
        self.assertTrue(all(n > 1000 for n in checked.values()), checked)

    def test_events_are_noted(self):
        events = set()
        runner.park(runner.MIN, runner.MIN, runner.MIN, runner.MIN, note=events.add)
        self.assertEqual(events, {'park p1 overflows', 'park p2 overflows', 'park p3 overflows',
                                  'park p4 overflows', 'park first saturates'})
        events.clear()
        runner.clarke(-(1 << 30), runner.MAX, note=events.add)
        self.assertEqual(events, {'clarke p2 overflows'})

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'the pattern generator needs numpy')
    def test_patterns_are_the_generator_output(self):
        import ControllerClarkePark as suite
        folder = HERE.parent / 'Patterns/DSP/Controller'
        for name, files in suite.patterns().items():
            for file, text in files.items():
                self.assertEqual((folder / name / file).read_text(), text, file)


if __name__ == '__main__':
    unittest.main()
