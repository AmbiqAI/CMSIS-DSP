#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the verdict of run_boolean_distance_words.py:
python3 -m unittest Testing/Regression/test_run_boolean_distance_words.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_boolean_distance_words as words  # noqa: E402


class Verdict(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_no_failure(self):
        self.assertEqual(words.PASS, 'PASS: 320 boolean distance cases')
        self.assertTrue(words.verdict(f'boot\n{words.PASS}\r\n', 0, False))
        self.assertFalse(words.verdict(f'{words.PASS}\n', 1, False))
        self.assertFalse(words.verdict('', 0, False))
        self.assertFalse(words.verdict('PASS: 319 boolean distance cases\n', 0, False))
        self.assertFalse(words.verdict(f'FAIL: HardFault\n{words.PASS}\n', 0, False))

    def test_control_expects_every_multiple_of_32(self):
        lines = words.expected(True)
        self.assertEqual(len(set(lines)), 2 * 7 * 10)
        self.assertIn('FAIL: counts numberOfBools=0 pA read past its end', lines)
        self.assertIn('FAIL: yule numberOfBools=256 pB read past its end', lines)
        self.assertFalse(any('numberOfBools=33 ' in x for x in lines))
        self.assertTrue(words.verdict('\n'.join(lines), 1, True))
        self.assertFalse(words.verdict('\n'.join(lines[:-1]), 1, True))
        self.assertFalse(words.verdict('\n'.join(lines + [words.PASS]), 1, True))
        self.assertFalse(words.verdict('\n'.join(lines + ['FAIL: fault outside the guard']), 1, True))
        self.assertFalse(words.verdict(words.PASS, 0, True))


if __name__ == '__main__':
    unittest.main()
