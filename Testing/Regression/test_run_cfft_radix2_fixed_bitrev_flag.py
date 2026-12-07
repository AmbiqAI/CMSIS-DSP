#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the verdict of run_cfft_radix2_fixed_bitrev_flag.py:
python3 -m unittest Testing/Regression/test_run_cfft_radix2_fixed_bitrev_flag.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cfft_radix2_fixed_bitrev_flag as flag  # noqa: E402


def case_lines():
    return [f'CASE: {t} {d} len {n} flag1 0x0123abcd flag0 0x89ef4567'
            for n in flag.LENGTHS for d in ('forward', 'inverse') for t in flag.TYPES]


class Verdict(unittest.TestCase):
    def test_pass_needs_every_case_the_exact_line_and_no_failure(self):
        cases = case_lines()
        self.assertEqual(len(cases), 36)
        good = '\n'.join(['boot', *cases, 'PASS: 36 radix-2 bitReverseFlag cases (dsp)\r'])
        self.assertTrue(flag.verdict(good, 0, set(), 'dsp'))
        self.assertFalse(flag.verdict(good, 1, set(), 'dsp'))
        self.assertFalse(flag.verdict(good, 0, set(), 'helium'))
        self.assertFalse(flag.verdict('\n'.join([*cases[1:], flag.expected(set(), 'dsp')[0]]), 0, set(), 'dsp'))
        self.assertFalse(flag.verdict('\n'.join([*cases, cases[0], flag.expected(set(), 'dsp')[0]]), 0, set(),
                                      'dsp'))
        self.assertFalse(flag.verdict(good + '\nFAIL: q15 forward len 16 wrote past the buffer', 0, set(), 'dsp'))
        self.assertFalse(flag.verdict('', 0, set(), 'dsp'))

    def test_control_expects_every_case_of_the_replaced_kernels(self):
        for replaced, count in (({'q15'}, 18), ({'q31'}, 18), ({'q15', 'q31'}, 36)):
            lines = flag.expected(replaced, 'helium')
            self.assertEqual(len(set(lines)), count + 1)
            self.assertEqual(lines[-1], f'FAIL: {count} of 36 radix-2 bitReverseFlag cases (helium)')
            log = '\n'.join(case_lines() + lines)
            self.assertTrue(flag.verdict(log, 1, replaced, 'helium'))
            self.assertFalse(flag.verdict('\n'.join(case_lines() + lines[1:]), 1, replaced, 'helium'))
            self.assertFalse(flag.verdict(log + '\nFAIL: q31 inverse len 16 init', 1, replaced, 'helium'))
            self.assertFalse(flag.verdict('\n'.join(case_lines() + flag.expected(set(), 'helium')), 0, replaced,
                                          'helium'))
            self.assertFalse(flag.verdict('\n'.join(lines), 1, replaced, 'helium'))


if __name__ == '__main__':
    unittest.main()
