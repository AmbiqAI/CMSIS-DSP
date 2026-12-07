#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the verdict of run_chebyshev_empty.py:
python3 -m unittest Testing/Regression/test_run_chebyshev_empty.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_chebyshev_empty as cheb  # noqa: E402

UPSTREAM = {'f32', 'f16', 'f64'}


class Verdict(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_no_failure(self):
        for image in ('helium', 'scalar'):
            self.assertTrue(cheb.verdict(f'boot\n{cheb.PASS}\r\n', 0, image, set()))
            self.assertFalse(cheb.verdict(f'{cheb.PASS}\n', 1, image, set()))
            self.assertFalse(cheb.verdict('', 0, image, set()))
            self.assertFalse(cheb.verdict('PASS: 77 Chebyshev distance cases\n', 0, image, set()))
            self.assertFalse(cheb.verdict(f'FAIL: HardFault\n{cheb.PASS}\n', 0, image, set()))

    def test_pass_counts_every_case(self):
        self.assertEqual(cheb.PASS, 'PASS: 78 Chebyshev distance cases')

    def test_control_expects_the_upstream_failures(self):
        self.assertEqual(cheb.expected('scalar', UPSTREAM), [
            'FAIL: f32 blockSize=0 pA read past its end', 'FAIL: f16 blockSize=0 pA read past its end',
            f'FAIL: f64 blockSize=0 pA {cheb.F64_MINUS_MAX}',
            'FAIL: f32 blockSize=0 pB read past its end', 'FAIL: f16 blockSize=0 pB read past its end',
            f'FAIL: f64 blockSize=0 pB {cheb.F64_MINUS_MAX}'])
        self.assertEqual(cheb.expected('helium', UPSTREAM), [f'FAIL: f64 blockSize=0 {b} {cheb.F64_MINUS_MAX}'
                                                             for b in ('pA', 'pB')])
        self.assertEqual(cheb.expected('helium', {'f32', 'f16'}), [cheb.PASS])
        for image in ('helium', 'scalar'):
            lines = cheb.expected(image, UPSTREAM)
            self.assertTrue(cheb.verdict('\n'.join(lines), 1, image, UPSTREAM))
            self.assertFalse(cheb.verdict('\n'.join(lines[:-1]), 1, image, UPSTREAM))
            self.assertFalse(cheb.verdict('\n'.join(lines + [cheb.PASS]), 1, image, UPSTREAM))
            self.assertFalse(cheb.verdict('\n'.join(lines + ['FAIL: fault outside the guard']), 1, image, UPSTREAM))
            self.assertFalse(cheb.verdict(cheb.PASS, 0, image, UPSTREAM))


if __name__ == '__main__':
    unittest.main()
