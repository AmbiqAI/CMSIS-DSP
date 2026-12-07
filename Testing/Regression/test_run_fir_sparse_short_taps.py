#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model and verdict of run_fir_sparse_short_taps.py:
python3 -m unittest Testing/Regression/test_run_fir_sparse_short_taps.py"""
from pathlib import Path
import itertools
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_fir_sparse_short_taps as runner  # noqa: E402


class Model(unittest.TestCase):
    def test_by_hand(self):
        self.assertEqual(runner.model('q15', [16384], [1], [100, -200, 300]), [0, 50, -100])
        self.assertEqual(runner.model('q15', [-32768], [0], [-32768]), [32767])
        self.assertEqual(runner.model('q7', [64, 64], [0, 1], [100, 100]), [50, 100])
        # (x * c) >> 32 per tap, wrapped to 32 bits, then shifted left once.
        self.assertEqual(runner.model('q31', [1 << 30], [0], [1 << 30]), [1 << 29])
        self.assertEqual(runner.model('q31', [-(1 << 31)], [0], [-(1 << 31)]), [-(1 << 31)])
        self.assertEqual(runner.model('f32', [0.75, 0.5], [0, 2], [1.0, 2.0, 4.0]), [0.75, 1.5, 3.5])

    def test_cases(self):
        for kind in runner.TYPES:
            rows = runner.cases(kind)
            self.assertEqual(rows, runner.cases(kind))
            self.assertEqual(len(rows), len(runner.TAPS) * len(runner.BLOCKS) * len(runner.KINDS))
            self.assertEqual({row[:2] for row in rows}, set(itertools.product(runner.TAPS, runner.BLOCKS)))
            for taps, block, delays, coefs, x, y in rows:
                self.assertEqual((len(delays), len(coefs), len(x)), (taps, taps, runner.CALLS * block))
                self.assertEqual(len(y), runner.CALLS * block if taps else 0)
                self.assertTrue(all(0 <= d <= runner.MAX_DELAY for d in delays))
            if kind != 'f32':
                lo, hi = runner.edges(kind)[0], runner.edges(kind)[-1]
                values = {v for row in rows if row[0] == 1 for v in row[3] + row[4]}
                self.assertTrue({lo, hi} <= values)
        self.assertEqual(runner.header(), runner.header())
        self.assertEqual(runner.lit('q31', -(1 << 31)), '(-2147483647 - 1)')
        self.assertEqual(runner.lit('f32', 0.75), '0x1.8000000000000p-1f')


class Verdict(unittest.TestCase):
    PASS = 'PASS: 400 sparse FIR cases, 3 calls each ({})'

    def test_pass(self):
        self.assertTrue(runner.verdict('dsp_unroll', 'boot\n' + self.PASS.format('dsp_unroll') + '\r\n', 0))
        self.assertFalse(runner.verdict('dsp_unroll', self.PASS.format('dsp_unroll'), 1))
        self.assertFalse(runner.verdict('dsp_unroll', self.PASS.format('helium'), 0))
        self.assertFalse(runner.verdict('dsp_unroll', '', 0))
        line = runner.failures('q7')[0]
        self.assertFalse(runner.verdict('dsp_unroll', f'{line}\n{self.PASS.format("dsp_unroll")}', 0))

    def test_control_needs_exactly_the_short_filters_of_the_replaced_kernels(self):
        for kind in runner.TYPES:
            lines = runner.failures(kind)
            self.assertEqual(len(lines), 2 * len(runner.BLOCKS) * len(runner.KINDS))
            self.assertTrue(all(' taps=0 ' in l or ' taps=1 ' in l for l in lines))
        replaced = {'f32', 'q15'}
        want = runner.failures('f32') + runner.failures('q15')
        log = '\n'.join(want + [f'FAIL: {len(want)} sparse FIR cases (helium)'])
        self.assertTrue(runner.verdict('helium', log, 0, replaced))
        self.assertFalse(runner.verdict('helium', log, 0, {'f32'}))
        self.assertFalse(runner.verdict('helium', log, 0))
        self.assertFalse(runner.verdict('plain_c', log, 0, replaced))
        short = '\n'.join(want[1:] + [f'FAIL: {len(want) - 1} sparse FIR cases (helium)'])
        self.assertFalse(runner.verdict('helium', short, 0, replaced))
        self.assertFalse(runner.verdict('helium', self.PASS.format('helium'), 0, replaced))


if __name__ == '__main__':
    unittest.main()
