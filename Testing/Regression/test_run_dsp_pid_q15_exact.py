#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Q15 PID exactness regression."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_dsp_pid_q15_exact as runner  # noqa: E402


class PIDModel(unittest.TestCase):
    def test_both_negative_control_and_carried_state(self):
        gains, state, inputs = runner.cases()[0]
        outputs, states = runner.expected(gains, state, inputs)
        self.assertEqual(outputs[0], 0)
        self.assertEqual(states[0], (-32767, 0, 0))
        self.assertEqual(outputs, [0, 0, -1, -1, 0])
        self.assertEqual(states[-1], (-32767, 0, 0))

    def test_saturation_and_negative_truncation(self):
        self.assertEqual(runner.step((32767, 32767, 32767),
                                     (32767, 32767, 32767), 32767)[0], 32767)
        self.assertEqual(runner.step((-32768, -32768, -32768),
                                     (32767, 32767, -32768), 32767)[0], -32768)
        self.assertEqual(runner.step((1, 0, 0), (0, 0, 0), -1)[0], -1)

    def test_case_matrix_and_determinism(self):
        rows = runner.cases()
        self.assertEqual(rows, runner.cases())
        edges = (-32768, -1, 0, 1, 32767)
        self.assertEqual({(g, x[0]) for g, _, x in rows[1:626]},
                         set(itertools.product(itertools.product(edges, repeat=3), edges)))
        self.assertTrue(all(len(x) == 5 for _, _, x in rows))
        self.assertEqual(len(rows), 1138)
        self.assertEqual(runner.header(rows), runner.header(rows))


if __name__ == '__main__':
    unittest.main()
