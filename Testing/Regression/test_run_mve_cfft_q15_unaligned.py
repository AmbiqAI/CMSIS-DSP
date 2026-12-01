#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case plan and log matching of run_mve_cfft_q15_unaligned.py:
python3 -m unittest Testing/Regression/test_run_mve_cfft_q15_unaligned.py"""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_cfft_q15_unaligned as cf  # noqa: E402


class Plan(unittest.TestCase):
    def test_every_length_runs_both_directions_aligned_and_unaligned(self):
        self.assertEqual(cf.LENGTHS, (16, 32, 64, 128, 256, 512, 1024, 2048, 4096))
        self.assertEqual(cf.CALLS, 9 * 2 * 2 * 2)

    def test_builds_cover_the_helium_and_dsp_paths(self):
        self.assertEqual([b[1] for b in cf.BUILDS], ['cortex-m55', 'cortex-m55+nomve'])
        self.assertEqual([b[2] for b in cf.BUILDS], ['helium', 'dsp'])


class FaultLine(unittest.TestCase):
    def test_accepts_both_fault_forms_the_image_prints(self):
        # The UNALIGNED UsageFault (hardware and FVP), and a guard hit should
        # a faulting kernel overrun the buffer instead on some implementation.
        for line in ('FAULT: CFFT Q15 forward len 16 brev 0 offset 2 UFSR 0x0100 PC 0x00000632',
                     'FAULT: CFFT Q15 inverse len 4096 brev 1 offset 2 guard MMFAR 0x700306c0 PC 0x000009a4'):
            self.assertTrue(re.fullmatch(cf.FAULT_LINE, line), line)

    def test_rejects_an_aligned_fault_and_other_lines(self):
        for line in ('FAULT: CFFT Q15 forward len 16 brev 0 offset 0 UFSR 0x0100 PC 0x00000632',
                     'FAIL: 36 of 72 CFFT Q15 calls faulted (helium)',
                     'PASS: 72 CFFT Q15 alignment calls (helium)'):
            self.assertFalse(re.fullmatch(cf.FAULT_LINE, line), line)


if __name__ == '__main__':
    unittest.main()
