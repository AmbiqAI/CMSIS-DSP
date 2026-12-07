#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for run_dsp_conv_q15_exact.py: python3 -m unittest Testing/Regression/test_run_dsp_conv_q15_exact.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_dsp_conv_q15_exact as runner  # noqa: E402

ALL = set(runner.NAMES)


def narrow(s):
    return max(-32768, min(32767, s >> 15))


class CasePlan(unittest.TestCase):
    def test_reproducer_differs_by_one_hi_product_per_mac(self):
        a, b = runner.pools()['reproducer']
        self.assertEqual(a[0] * b[0], 32767)
        for macs in range(1, runner.POOL + 1):
            exact = macs * a[0] * b[0]
            self.assertEqual(narrow(exact), macs - 1)
            self.assertEqual(narrow(exact + macs), macs)

    def test_pools(self):
        pools = runner.pools()
        self.assertEqual(tuple(pools), runner.POOLS)
        for a, b in pools.values():
            self.assertEqual((len(a), len(b)), (runner.POOL, runner.POOL))
            self.assertTrue(all(-32768 <= v <= 32767 for v in a + b))
        self.assertTrue(all(v < 0 for v in pools['negative'][0] + pools['negative'][1]))
        self.assertTrue(set(pools['edges'][0] + pools['edges'][1]) <= set(runner.EDGES))
        self.assertEqual(runner.pools(), pools)

    def test_counts(self):
        self.assertEqual(runner.calls_per_pool(), {'conv': 121, 'correlate': 121, 'conv_partial': 6229})
        self.assertEqual(runner.total_calls(), 25884)
        text = runner.header(runner.pools())
        self.assertEqual(text, runner.header(runner.pools()))
        self.assertIn('CQ_CALLS[3] = {121, 121, 6229}', text)


class ControlVerdict(unittest.TestCase):
    LOG = '\n'.join(f'FAIL: arm_{k}_q15 reproducer 9 of 121 calls' for k in runner.NAMES)

    def test_accepts_reproducer_failures(self):
        self.assertEqual(runner.control_verdict(self.LOG, ALL), (True, ''))
        self.assertEqual(runner.control_verdict(self.LOG + '\nFAIL: arm_conv_partial_q15 full 3 of 6229 calls', ALL),
                         (True, ''))

    def test_rejects(self):
        self.assertFalse(runner.control_verdict(self.LOG + '\nPASS: 1 Q15 convolution and correlation calls (dsp)',
                                                ALL)[0])
        self.assertFalse(runner.control_verdict(self.LOG.split('\n', 1)[1], ALL)[0])
        self.assertFalse(runner.control_verdict(self.LOG, ALL - {'conv'})[0])
        self.assertFalse(runner.control_verdict(self.LOG + '\nFAIL: HardFault in arm_conv_q15 (dsp)', ALL)[0])
        self.assertFalse(runner.control_verdict('', ALL)[0])


if __name__ == '__main__':
    unittest.main()
