#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model and the verdict of run_mve_vinverse_f16.py:
python3 -m unittest Testing/Regression/test_run_mve_vinverse_f16.py"""
from fractions import Fraction
import math
from pathlib import Path
import random
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_mve_vinverse_f16 as vi  # noqa: E402

TEST_C = (HERE / 'mve_vinverse_f16.c').read_text()


class Model(unittest.TestCase):
    def test_round_f16_matches_the_float16_type(self):
        rng = random.Random(9)
        for _ in range(3000):
            v = Fraction(rng.randrange(1, 1 << 20), rng.randrange(1, 1 << 20)) * Fraction(2) ** rng.randrange(-30, 16)
            self.assertEqual(vi.round_f16(v), vi.f16_bits(float(v)) if float(v) < 65520 else vi.INFINITY, v)

    def test_the_special_inputs(self):
        self.assertEqual(vi.expected(0x0000), vi.INFINITY)
        self.assertEqual(vi.expected(0x7C00), 0x0000)
        self.assertEqual(vi.expected(0x7E00), vi.NAN)
        self.assertEqual(vi.expected(0x7C01), vi.NAN)
        with self.assertRaises(ValueError):
            vi.expected(0x8000)

    def test_ends_of_the_range(self):
        # 1/x overflows for every subnormal up to 2^-16; 1/65504 is a subnormal.
        self.assertEqual(vi.expected(0x0001), vi.INFINITY)
        self.assertEqual(vi.expected(0x00FF), vi.INFINITY)
        self.assertEqual(vi.expected(0x0100), vi.INFINITY)             # 1/2^-16
        self.assertEqual(vi.expected(0x0101), vi.f16_bits(65280.0))    # 1/(2^-16 + 2^-24)
        self.assertEqual(vi.expected(0x7BFF), 0x0100)
        self.assertEqual(vi.expected(0x7400), 0x0400)   # 1/2^14 is the smallest normal
        self.assertEqual(vi.expected(0x0400), 0x7400)

    def test_a_significand_of_all_ones_rounds_up(self):
        # 1/(2 - 2^-10) lies just above the tie between 0.5 and its successor.
        self.assertEqual(vi.expected(0x3FFF), 0x3801)
        self.assertEqual(vi.expected(0x07FF), 0x7001)

    def test_every_normal_is_the_correctly_rounded_reciprocal(self):
        for m in range(0x0400, 0x7C00, 7):
            x = vi.f16_from_bits(m)
            r = vi.f16_from_bits(vi.expected(m))
            below, above = vi.f16_from_bits(vi.expected(m) - 1), vi.f16_from_bits(vi.expected(m) + 1)
            if vi.expected(m) not in (0, vi.INFINITY):
                self.assertLessEqual(abs(r - 1 / x), abs(below - 1 / x), hex(m))
                self.assertLessEqual(abs(r - 1 / x), abs(above - 1 / x) if not math.isinf(above) else math.inf)

    def test_header(self):
        text = vi.header()
        words = [int(w, 16) for w in re.findall(r'0x([0-9A-F]{4})U', text)]
        self.assertEqual(len(words), 0x8000)
        self.assertEqual(words[0x3C00], 0x3C00)
        self.assertEqual(words[0], vi.INFINITY)
        self.assertIn('VINV16_EXPECTED[32768]', text)


class Verdict(unittest.TestCase):
    def test_lines_are_the_ones_the_image_prints(self):
        self.assertIn('printf("PASS: 65536 vinverse inputs (" IMAGE ")\\n")', TEST_C)
        self.assertIn('printf("FAIL: arm_vinverse_f16 %u of 65536 inputs (%u of %u outputs)\\n"', TEST_C)

    def test_pass_needs_the_line_alone(self):
        for image in ('helium', 'scalar'):
            log = f'INFO: 197074 outputs in 1229 blocks\n{vi.pass_line(image)}\r\n'
            self.assertIsNone(vi.verdict(image, log, False))
            self.assertIsNotNone(vi.verdict(image, '', False))
            self.assertIsNotNone(vi.verdict(image, f'{log}FAIL: arm_vinverse_f16 wrote past 8 outputs\n', False))
        self.assertIsNotNone(vi.verdict('helium', vi.pass_line('scalar'), False))

    def test_control_needs_the_helium_summary_alone(self):
        line = 'FAIL: arm_vinverse_f16 20680 of 65536 inputs (61000 of 197074 outputs)'
        self.assertIsNone(vi.verdict('helium', f'  1/0x0000: 0x7BFF, expected 0x7C00\n{line}\n', True))
        self.assertIsNotNone(vi.verdict('helium', 'FAIL: arm_vinverse_f16 0 of 65536 inputs (0 of 1 outputs)', True))
        self.assertIsNotNone(vi.verdict('helium', vi.pass_line('helium'), True))
        self.assertIsNotNone(vi.verdict('helium', f'{line}\nFAIL: arm_vinverse_f16 wrote past 8 outputs', True))
        self.assertIsNotNone(vi.verdict('helium', line.replace('vinverse', 'vlog'), True))
        self.assertIsNone(vi.verdict('scalar', vi.pass_line('scalar'), True))
        self.assertIsNotNone(vi.verdict('scalar', line, True))

    def test_scalar_kernel_builds_as_variant_f(self):
        self.assertEqual(vi.scalar_kernel_flags(['-mcpu=cortex-m55+nomve', '-O3']),
                         ['-mcpu=cortex-m55', '-O3', '-DARM_MATH_AUTOVECTORIZE'])


if __name__ == '__main__':
    unittest.main()
