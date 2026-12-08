#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the cases and the verdict of run_fast_math_atan2_f16_zero.py:
python3 -m unittest Testing/Regression/test_run_fast_math_atan2_f16_zero.py"""
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_fast_math_atan2_f16_zero as at  # noqa: E402

TEST_C = (HERE / 'fast_math_atan2_f16_zero.c').read_text()
KERNEL_C = (HERE.parents[1] / 'Source/FastMathFunctions/arm_atan2_f16.c').read_text()
STATUS_H = (HERE.parents[1] / 'Include/arm_math_types.h').read_text()


class Cases(unittest.TestCase):
    def test_constants_are_the_kernels(self):
        self.assertIn('#define PIF16 3.14f16', KERNEL_C)
        self.assertIn('#define PI16HALF 1.571f16', KERNEL_C)
        self.assertEqual(at.f16_bits(3.14), at.PIF16)
        self.assertEqual(at.f16_bits(1.571), at.PI16HALF)
        self.assertEqual(at.f16_bits(1.25), at.ONE_AND_A_QUARTER)
        self.assertRegex(STATUS_H, r'ARM_MATH_NANINF\s*=\s*-4')
        self.assertRegex(STATUS_H, r'ARM_MATH_SUCCESS\s*=\s*0')

    def test_cases(self):
        plan = at.cases()
        self.assertEqual(len(plan), 18)
        self.assertEqual(len(set((y, x) for y, x, _, _ in plan)), 18)
        for y, x, status, result in plan:
            if x in at.NEGATIVE_X:
                self.assertIn(y, at.ZEROS)
                self.assertEqual((status, result), (at.SUCCESS, at.PIF16 | y))
            elif y in at.ZEROS:
                self.assertEqual((status, result), (at.NANINF, at.CANARY))
            else:
                self.assertEqual((status, result), (at.SUCCESS, at.PI16HALF | (y & 0x8000)))
        self.assertTrue(all(x & 0x8000 and x & 0x7FFF for x in at.NEGATIVE_X))
        self.assertIn(0x8001, at.NEGATIVE_X)
        self.assertIn(0xFBFF, at.NEGATIVE_X)

    def test_header(self):
        text = at.header(at.cases())
        rows = re.findall(r'\{0x([0-9A-F]{4})U, 0x([0-9A-F]{4})U, (-?\d+), 0x([0-9A-F]{4})U\}', text)
        self.assertEqual([tuple(int(v, 16) if k != 2 else int(v) for k, v in enumerate(r)) for r in rows], at.cases())
        self.assertIn('#define AT16_CASE_COUNT 18U', text)
        self.assertIn('#define CANARY 0x5A5AU', TEST_C)


class Verdict(unittest.TestCase):
    def setUp(self):
        self.plan = at.cases()

    def test_lines_are_the_ones_the_image_prints(self):
        self.assertIn('printf("FAIL: atan2_f16 (0x%04X, 0x%04X): expected %d 0x%04X, got %d 0x%04X\\n"', TEST_C)
        self.assertIn('printf("PASS: %u atan2_f16 zero-operand cases\\n"', TEST_C)

    def test_pass_needs_the_line_alone(self):
        for clang in (False, True):
            self.assertIsNone(at.verdict(f'boot\n{at.pass_line(self.plan)}\r\n', self.plan, False, clang))
            self.assertIsNotNone(at.verdict('', self.plan, False, clang))
            self.assertIsNotNone(at.verdict(at.upstream_failures(self.plan)[0], self.plan, False, clang))

    def test_gcc_control_needs_exactly_the_minus_zero_cases(self):
        lines = at.upstream_failures(self.plan)
        self.assertEqual(len(lines), 5)
        self.assertTrue(all('(0x8000, ' in x and 'expected 0 0xC248, got 0 0x4248' in x for x in lines))
        self.assertIsNone(at.verdict('\n'.join(lines), self.plan, True, False))
        self.assertIsNotNone(at.verdict('\n'.join(lines[:-1]), self.plan, True, False))
        self.assertIsNotNone(at.verdict(at.pass_line(self.plan), self.plan, True, False))

    def test_clang_control_keeps_signbit_and_passes(self):
        self.assertIsNone(at.verdict(at.pass_line(self.plan), self.plan, True, True))
        self.assertIsNotNone(at.verdict('\n'.join(at.upstream_failures(self.plan)), self.plan, True, True))


if __name__ == '__main__':
    unittest.main()
