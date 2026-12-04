#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the IIR lattice state copy regression."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_iir_lattice_state_copy as runner  # noqa: E402


class LatticeModel(unittest.TestCase):
    def test_q15_by_hand(self):
        # f = 200 - 50 = 150, g = 75 + 100 = 175, out = (175 + 150) / 2 truncated.
        out, state = runner.lattice('q15', [16384], [16384, 16384], [100, 0], [200])
        self.assertEqual((out, state), ([162], [150, 150]))
        # The next call reads state[0]: 150 after the full copy, the stale 175 when nothing is moved back.
        self.assertEqual(runner.lattice('q15', [16384], [16384, 16384], state, [200])[0], [168])
        stale = runner.lattice('q15', [16384], [16384, 16384], [100, 0], [200], copy=0)[1]
        self.assertEqual(stale, [175, 150])
        self.assertEqual(runner.lattice('q15', [16384], [16384, 16384], stale, [200])[0], [172])

    def test_q31_saturation_and_truncation_by_hand(self):
        out, state = runner.lattice('q31', [1 << 30], [1 << 26, 1 << 26], [-(1 << 31), 0], [(1 << 31) - 1])
        self.assertEqual(out, [(1 << 25) - 1])
        self.assertEqual(state, [(1 << 31) - 1, (1 << 31) - 1])
        self.assertEqual(runner.wrap32(1 << 31), -(1 << 31))
        self.assertEqual(runner.sat(-40000, 16), -32768)

    def test_case_plan(self):
        for kind in runner.TYPES:
            rows = runner.cases(kind)
            self.assertEqual(rows, runner.cases(kind))
            self.assertEqual(len(rows), 126)
            self.assertEqual({row[:2] for row in rows}, set(itertools.product(runner.STAGES, runner.BLOCKS)))
            lo, hi = runner.EDGES[kind][0], runner.EDGES[kind][-1]
            values = {e for row in rows for part in row[2:] for e in part}
            self.assertTrue({lo, hi} <= values)
            self.assertTrue(all(lo <= e <= hi for e in values))
        self.assertTrue(all(abs(e) <= runner.V31 for row in runner.cases('q31') for e in row[3]))
        self.assertEqual(runner.header(), runner.header())
        self.assertEqual(runner.lit(-(1 << 31)), '(-2147483647 - 1)')

    def test_upstream_copy_keeps_first_call_outputs_and_breaks_state(self):
        for kind in runner.TYPES:
            for i, row in enumerate(runner.cases(kind)):
                ns, bs = row[:2]
                want, got = runner.expected(kind, row), runner.expected(kind, row, ns - 1)
                self.assertEqual(got[0][:bs], want[0][:bs])
                self.assertIsNotNone(runner.first_failure(kind, i, row, ns - 1))
        self.assertEqual(runner.first_failure('q15', 0, runner.cases('q15')[0], 1), None)
        self.assertTrue(runner.first_failure('q15', 0, runner.cases('q15')[0], 0).startswith(
            'FAIL: q15 case=0 stages=1 block=1 call=0 state=0 '))


class Verdict(unittest.TestCase):
    PASS = 'PASS: 126 q15 and 126 q31 IIR lattice cases, 3 calls each ({})'

    def test_pass_and_failures(self):
        self.assertTrue(runner.verdict('dsp', 'boot\n' + self.PASS.format('dsp') + '\n', 0))
        self.assertFalse(runner.verdict('dsp', self.PASS.format('dsp'), 1))
        self.assertFalse(runner.verdict('dsp', self.PASS.format('plain_c'), 0))
        self.assertFalse(runner.verdict('dsp', 'FAIL: q15 case=0\n' + self.PASS.format('dsp'), 0))
        self.assertFalse(runner.verdict('dsp', '', 0))

    def test_control_needs_exactly_the_model_failures(self):
        want = runner.upstream_failures(('q15', 'q31'))
        self.assertEqual(len(want), 252)
        log = '\n'.join(want + ['FAIL: 252 IIR lattice cases (dsp)'])
        self.assertTrue(runner.verdict('dsp', log, 0, ('q15', 'q31')))
        self.assertFalse(runner.verdict('dsp', log, 0))
        self.assertFalse(runner.verdict('dsp', log, 0, ('q15',)))
        self.assertFalse(runner.verdict('dsp', '\n'.join(want[1:] + ['FAIL: 251 IIR lattice cases (dsp)']),
                                        0, ('q15', 'q31')))
        self.assertFalse(runner.verdict('dsp', self.PASS.format('dsp'), 0, ('q15', 'q31')))
        self.assertTrue(runner.verdict('plain_c', self.PASS.format('plain_c'), 0, ('q15', 'q31')))
        self.assertFalse(runner.verdict('dsp_unroll', log, 0, ('q15', 'q31')))


if __name__ == '__main__':
    unittest.main()
