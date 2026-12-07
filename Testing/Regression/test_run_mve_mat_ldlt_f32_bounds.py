#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the verdict of run_mve_mat_ldlt_f32_bounds.py:
python3 -m unittest Testing/Regression/test_run_mve_mat_ldlt_f32_bounds.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_mat_ldlt_f32_bounds as ldlt  # noqa: E402


class Verdict(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_no_failure(self):
        self.assertEqual(ldlt.PASS, 'PASS: 69 MVE LDL^t f32 bounds cases')
        self.assertTrue(ldlt.verdict(f'boot\n{ldlt.PASS}\r\n', 0, False))
        self.assertFalse(ldlt.verdict(f'{ldlt.PASS}\n', 1, False))
        self.assertFalse(ldlt.verdict('', 0, False))
        self.assertFalse(ldlt.verdict('PASS: 68 MVE LDL^t f32 bounds cases\n', 0, False))
        self.assertFalse(ldlt.verdict(f'{ldlt.expected(True)[0]}\n{ldlt.PASS}\n', 0, False))

    def test_control_expects_every_case_but_n1_past_l(self):
        lines = ldlt.expected(True)
        self.assertEqual(len(set(lines)), 66)
        self.assertFalse(any(' n=1 ' in line for line in lines))
        self.assertTrue(all(line.endswith('access past L') for line in lines))
        self.assertTrue(ldlt.verdict('\n'.join(lines), 0, True))
        self.assertFalse(ldlt.verdict('\n'.join(lines[:-1]), 0, True))
        self.assertFalse(ldlt.verdict('\n'.join(lines + [ldlt.PASS]), 0, True))
        self.assertFalse(ldlt.verdict('\n'.join(lines + ['FAIL: fault outside a call or a guard']), 0, True))
        self.assertFalse(ldlt.verdict('\n'.join(line.replace('past L', 'past D') for line in lines), 0, True))
        self.assertFalse(ldlt.verdict(ldlt.PASS, 0, True))


if __name__ == '__main__':
    unittest.main()
