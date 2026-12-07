#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the LMS post-shift regression."""
import itertools
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lms_post_shift as runner  # noqa: E402


def upstream_on_target(acc, kind, post_shift):
    """The upstream expression with Cortex-M register shifts: a shift by 32 or more gives 0."""
    if kind == 'q15':
        lshift = 15 - post_shift
        ushift = 32 - lshift
    else:
        ushift = post_shift + 1
        lshift = 32 - ushift
    acc_l, acc_h = acc & 0xffffffff, (acc >> 32) & 0xffffffff
    high = (acc_h << ushift) & 0xffffffff if ushift < 32 else 0
    return runner.wrap((acc_l >> lshift) | high, 32)


class LMSModel(unittest.TestCase):
    def test_by_hand(self):
        row = (0, 1, 15, [-32768], [], [32767], [0])
        self.assertEqual(runner.outputs('q15', row), ([-32768], [-32768]))
        row = (0, 1, 0, [-32768], [], [32767], [0])
        self.assertEqual(runner.outputs('q15', row), ([-32767], [32767]))
        row = (0, 1, 31, [-(1 << 31)], [], [-(1 << 31)], [5])
        self.assertEqual(runner.outputs('q31', row), ([0], [5]))
        row = (0, 1, 0, [-(1 << 31)], [], [-(1 << 31)], [-1])
        self.assertEqual(runner.outputs('q31', row), ([-(1 << 31)], [(1 << 31) - 1]))
        row = (0, 2, 0, [1 << 30, -(1 << 30)], [3], [1, 2], [0, 0])
        self.assertEqual(runner.outputs('q31', row)[0], [1, -1])

    def test_fix_equals_upstream_on_target_at_every_post_shift(self):
        rng = random.Random(1)
        accs = [-(1 << 63), -(1 << 63) + 1, -(1 << 32), -(1 << 31) - 1, -1, 0, 1, (1 << 31), (1 << 63) - 1]
        accs += [rng.randint(-(1 << 63), (1 << 63) - 1) >> rng.randint(0, 40) for _ in range(2000)]
        for kind in runner.TYPES:
            for post_shift, acc in itertools.product(range(runner.TOP[kind] + 1), accs):
                self.assertEqual(upstream_on_target(acc, kind, post_shift),
                                 runner.wrap(acc >> (runner.TOP[kind] - post_shift), 32), (kind, post_shift, acc))

    def test_case_plan(self):
        for kind in runner.TYPES:
            rows = runner.cases(kind)
            self.assertEqual(rows, runner.cases(kind))
            self.assertEqual(len(rows), 2 * (runner.TOP[kind] + 1) * len(runner.TAPS) * len(runner.DATA))
            self.assertEqual({(r[0], r[1], r[2]) for r in rows},
                             set(itertools.product((0, 1), runner.TAPS, range(runner.TOP[kind] + 1))))
            lo, hi = runner.lo_hi(kind)
            accs = []
            for norm, taps, post_shift, coefs, state, inputs, refs in rows:
                values = coefs + state + inputs + refs
                self.assertTrue(all(lo <= v <= hi for v in values))
                self.assertEqual((len(coefs), len(state), len(inputs), len(refs)),
                                 (taps, taps - 1, runner.BLOCK, runner.BLOCK))
                if norm:
                    self.assertTrue(runner.norm_defined(kind, inputs, state))
                out, err = runner.outputs(kind, (norm, taps, post_shift, coefs, state, inputs, refs))
                self.assertTrue(all(lo <= v <= hi for v in out + err))
                buf = state + inputs
                accs += [sum(x * c for x, c in zip(buf[n:n + taps], coefs)) for n in range(runner.BLOCK)]
            self.assertLess(min(accs), -(1 << (2 * runner.BITS[kind] - 3)))
            self.assertGreater(max(accs), 1 << (2 * runner.BITS[kind] - 3))
            self.assertTrue(any(-(1 << 31) <= a < 0 for a in accs))
            self.assertTrue(any((a >> 32) not in (0, -1) for a in accs))
        self.assertEqual(runner.header(), runner.header())
        self.assertEqual(runner.lit(-(1 << 31)), '(-2147483647 - 1)')

    def test_normalized_reciprocal_inputs(self):
        self.assertEqual(runner.recip_inputs('q15', [0], []), [5])
        self.assertEqual(runner.recip_inputs('q15', [0, 0], [406]), [5, 0])
        self.assertFalse(runner.norm_defined('q15', [0, 0], [406]))
        self.assertEqual(runner.recip_inputs('q31', [0], []), [0x100])
        self.assertTrue(runner.norm_defined('q31', [(1 << 31) - 1], []))
        self.assertFalse(runner.norm_defined('q31', [-(1 << 31)], []))

    def test_verdicts(self):
        good = runner.passed_line('dsp')
        self.assertTrue(runner.verdict('dsp', good + '\n', 0))
        self.assertFalse(runner.verdict('dsp', good + '\n', 1))
        self.assertFalse(runner.verdict('dsp', good + '\nFAIL: x\n', 0))
        self.assertFalse(runner.verdict('plain_c', good + '\n', 0))
        flagged = ''.join(f'/u/{k}:150:46: runtime error: shift exponent 32 is too large for 32-bit type\n'
                          for k in runner.KERNELS)
        masks = 'FAIL: post_shift masks q15 lms=0x{:04x} norm=0x8000 q31 lms=0x80000000 norm=0x80000000\n'
        self.assertTrue(runner.host_control_verdict(flagged + masks.format(0x8000) + 'FAIL: 9 LMS\n', 1))
        self.assertTrue(runner.host_control_verdict(flagged + good + '\n', 1))
        self.assertFalse(runner.host_control_verdict(flagged + masks.format(0x8001), 1))
        self.assertFalse(runner.host_control_verdict(flagged.split('\n', 1)[1] + good, 1))
        self.assertFalse(runner.host_control_verdict(flagged + 'x.c:1:1: runtime error: other\n' + good, 1))
        self.assertFalse(runner.host_control_verdict(good, 1))
        self.assertTrue(runner.host_control_verdict(flagged + good + '\n', 0))
        for status in (-11, 2, 134):
            self.assertFalse(runner.host_control_verdict(flagged + masks.format(0x8000) + 'FAIL: 9 LMS\n', status))


if __name__ == '__main__':
    unittest.main()
