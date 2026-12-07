#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the verdict of run_mve_stats_tail_loads.py:
python3 -m unittest Testing/Regression/test_run_mve_stats_tail_loads.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_stats_tail_loads as stats  # noqa: E402


class Verdict(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_no_failure(self):
        self.assertEqual(len(stats.NAMES), 18)
        self.assertEqual(2 * sum(len(stats.lengths(n)) for n in stats.NAMES), 616)
        self.assertTrue(stats.verdict(f'boot\n{stats.PASS}\r\n', 0, set()))
        self.assertFalse(stats.verdict(f'{stats.PASS}\n', 1, set()))
        self.assertFalse(stats.verdict('', 0, set()))
        self.assertFalse(stats.verdict('PASS: 615 MVE statistics tail-load cases\n', 0, set()))
        self.assertFalse(stats.verdict(f'FAIL: arm_min_f16 n=3 last index differs\n{stats.PASS}\n', 0, set()))

    def test_control_expects_the_cases_with_a_partial_vector(self):
        for replaced, count in (({'arm_absmin_q7'}, 66), ({'arm_max_no_idx_q31'}, 12), ({'arm_min_f16'}, 28),
                                (set(stats.NAMES), 542)):
            lines = stats.expected(replaced)
            self.assertEqual(len(set(lines)), count)
            for name in replaced:
                whole = [n for n in stats.lengths(name) if n % stats.lanes(name) == 0]
                self.assertFalse(any(line.startswith(f'FAIL: {name} n={n} ') for line in lines for n in whole))
            self.assertTrue(stats.verdict('\n'.join(lines), 0, replaced))
            self.assertFalse(stats.verdict('\n'.join(lines[:-1]), 0, replaced))
            self.assertFalse(stats.verdict('\n'.join(lines + [stats.PASS]), 0, replaced))
            self.assertFalse(stats.verdict('\n'.join(lines + ['FAIL: fault outside the guard']), 0, replaced))
            self.assertFalse(stats.verdict(stats.PASS, 0, replaced))
        self.assertIn('FAIL: arm_absmin_q7 n=300 last read past its end', stats.expected({'arm_absmin_q7'}))


if __name__ == '__main__':
    unittest.main()
