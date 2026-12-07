#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for run_dsp_conv_partial_late_window.py:
python3 -m unittest Testing/Regression/test_run_dsp_conv_partial_late_window.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_dsp_conv_partial_late_window as runner  # noqa: E402

ALL = set(runner.KINDS)


class CasePlan(unittest.TestCase):
    def test_windows_cover_every_first_index_and_the_rest(self):
        for a in runner.LENGTHS:
            for b in runner.LENGTHS:
                rows = runner.windows(a, b)
                full = a + b - 1
                self.assertEqual({f for f, _ in rows}, set(range(full)))
                self.assertTrue(all(f + n <= full and n >= 1 for f, n in rows))
                self.assertIn((full - 1, 1), rows)
                self.assertEqual(len(rows), len(set(rows)))
        self.assertEqual(runner.window_count(), 6229)
        self.assertEqual(runner.late_count(), 810)

    def test_late_windows(self):
        self.assertTrue(runner.late(5, 5, 6))
        self.assertTrue(runner.late(9, 17, 18))
        self.assertFalse(runner.late(9, 17, 17))
        self.assertFalse(runner.late(1, 17, 17))

    def test_pools_scaling_and_nonzero_padding(self):
        pools = runner.pools()
        self.assertEqual(set(pools), ALL)
        for kind, (a, b) in pools.items():
            self.assertEqual(len(a), runner.POOL + runner.PAD)
            self.assertEqual(len(b), runner.POOL + runner.PAD)
            self.assertTrue(all(a[runner.POOL:]) and all(b[runner.POOL:]), kind)
        self.assertTrue(all(v >= 0 for v in pools['q15'][1]))
        self.assertTrue(all(pools['f32'][0] + pools['f32'][1]))
        self.assertTrue(all(abs(v) <= 2**(31 - runner.SHIFT) for v in pools['q31'][1]))
        self.assertGreater(2**runner.SHIFT, max(runner.LENGTHS))
        self.assertEqual(runner.pools(), pools)

    def test_header_is_deterministic(self):
        text = runner.header(runner.pools())
        self.assertEqual(text, runner.header(runner.pools()))
        self.assertIn('#define CPL_WINDOWS 6229U', text)
        self.assertIn('#define CPL_LATE 810U', text)


class ControlVerdict(unittest.TestCase):
    def test_accepts_late_failures_of_every_replaced_kernel(self):
        log = '\n'.join(f'FAIL: arm_conv_partial_{k} 7 of 6229 windows, 7 late' for k in runner.KINDS)
        self.assertEqual(runner.control_verdict(log, ALL), (True, ''))

    def test_rejects_pass_missing_kernel_or_early_failures(self):
        good = '\n'.join(f'FAIL: arm_conv_partial_{k} 7 of 6229 windows, 7 late' for k in runner.KINDS)
        self.assertFalse(runner.control_verdict(good + '\nPASS: 1 partial convolution calls (dsp)', ALL)[0])
        self.assertFalse(runner.control_verdict(good.split('\n', 1)[1], ALL)[0])
        self.assertFalse(runner.control_verdict(good.replace('7 late', '6 late', 1), ALL)[0])
        self.assertFalse(runner.control_verdict(good + '\nFAIL: HardFault in q15 (dsp)', ALL)[0])
        self.assertFalse(runner.control_verdict(good, ALL - {'q7'})[0])
        self.assertFalse(runner.control_verdict('', ALL)[0])


if __name__ == '__main__':
    unittest.main()
