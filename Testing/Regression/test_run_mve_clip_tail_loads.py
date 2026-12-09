#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the verdict of run_mve_clip_tail_loads.py:
python3 -m unittest Testing/Regression/test_run_mve_clip_tail_loads.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_clip_tail_loads as clip  # noqa: E402


class Verdict(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_no_failure(self):
        self.assertEqual(sum(len(clip.lengths(t)) for t in clip.LANES), 145)
        self.assertTrue(clip.verdict(f'boot\n{clip.PASS}\r\n', 0, set()))
        self.assertFalse(clip.verdict(f'{clip.PASS}\n', 1, set()))
        self.assertFalse(clip.verdict('', 0, set()))
        self.assertFalse(clip.verdict('PASS: 140 MVE clip tail-load cases\n', 0, set()))
        self.assertFalse(clip.verdict(f'FAIL: arm_clip_q7 n=3 result differs from the scalar clip\n{clip.PASS}\n',
                                      0, set()))

    def test_control_expects_every_case_of_the_replaced_kernels(self):
        for replaced, count in (({'q7'}, 53), ({'q31'}, 17), ({'f16'}, 29), (set(clip.LANES), 145)):
            lines = clip.expected(replaced)
            self.assertEqual(len(set(lines)), count)
            self.assertIn(f'FAIL: arm_clip_{min(replaced)} n=0 read past its end', lines)
            self.assertTrue(clip.verdict('\n'.join(lines), 0, replaced))
            self.assertFalse(clip.verdict('\n'.join(lines[:-1]), 0, replaced))
            self.assertFalse(clip.verdict('\n'.join(lines + [clip.PASS]), 0, replaced))
            self.assertFalse(clip.verdict('\n'.join(lines + ['FAIL: fault outside the guard']), 0, replaced))
            self.assertFalse(clip.verdict(clip.PASS, 0, replaced))


if __name__ == '__main__':
    unittest.main()
