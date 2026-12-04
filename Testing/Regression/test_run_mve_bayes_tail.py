#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the verdict of run_mve_bayes_tail.py:
python3 -m unittest Testing/Regression/test_run_mve_bayes_tail.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_bayes_tail as bayes  # noqa: E402


class Verdict(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_no_failure(self):
        self.assertTrue(bayes.verdict(f'boot\n{bayes.PASS}\r\n', 0, set()))
        self.assertFalse(bayes.verdict(f'{bayes.PASS}\n', 1, set()))
        self.assertFalse(bayes.verdict('', 0, set()))
        self.assertFalse(bayes.verdict('PASS: 59 Gaussian Bayes tail cases\n', 0, set()))
        self.assertFalse(bayes.verdict(f'{bayes.expected({"f32"})[0]}\n{bayes.PASS}\n', 0, set()))

    def test_control_expects_every_case_of_the_replaced_kernels(self):
        for replaced, count in (({'f32'}, 18), ({'f16'}, 42), ({'f32', 'f16'}, 60)):
            lines = bayes.expected(replaced)
            self.assertEqual(len(set(lines)), count)
            self.assertTrue(bayes.verdict('\n'.join(lines), 0, replaced))
            self.assertFalse(bayes.verdict('\n'.join(lines[:-1]), 0, replaced))
            self.assertFalse(bayes.verdict('\n'.join(lines + [bayes.PASS]), 0, replaced))
            self.assertFalse(bayes.verdict('\n'.join(lines + ['FAIL: fault outside the guard']), 0, replaced))
            self.assertFalse(bayes.verdict(bayes.PASS, 0, replaced))


if __name__ == '__main__':
    unittest.main()
