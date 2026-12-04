#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case count, the kernel list and the verdicts of run_mve_fixed_fft_reference.py:
python3 -m unittest Testing/Regression/test_run_mve_fixed_fft_reference.py"""
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import fvp_ci_plan as plan  # noqa: E402
import run_mve_fixed_fft_reference as fft  # noqa: E402

TEST_C = (HERE / 'mve_fixed_fft_reference.c').read_text()
MODELS = REPO / 'Testing/hct/host_reference/helium_order'
PASS = 'PASS: 720 fixed-point FFT cases, 1308160 elements'
SUMMARIES = [f'FAIL: {kernel} 180 of 180 cases (180 of 327040 elements)' for _, kernel in fft.KERNELS]


def log(*lines):
    return '\n'.join(('telnetterminal0: Listening for serial connection on port 5000', '', *lines,
                      'Info: /OSCI/SystemC: Simulation stopped by user.')) + '\n'


class Plan(unittest.TestCase):
    def test_the_case_count_is_the_image_loops(self):
        self.assertIn('for (n = 16U; n <= MAX_REAL / 2U; n *= 2U)', TEST_C)
        self.assertIn('for (flags = 0U; flags < 4U; flags++)', TEST_C)
        longest = int(re.search(r'#define MAX_REAL (\d+)U', TEST_C).group(1)) // 2
        kinds = int(re.search(r'#define KINDS (\d+)U', TEST_C).group(1))
        lengths = [1 << k for k in range(4, 14) if 1 << k <= longest]
        self.assertEqual(fft.CASES_PER_KERNEL, len(lengths) * 4 * kinds)
        self.assertEqual(fft.CASES_PER_KERNEL * len(fft.KERNELS), 720)

    def test_every_kernel_has_a_model_and_is_planned(self):
        self.assertEqual(sorted(plan.HELIUM_FFT), sorted(f'{kernel}.c' for _, kernel in fft.KERNELS))
        for family, kernel in fft.KERNELS:
            self.assertTrue((REPO / 'Source' / family / f'{kernel}.c').is_file(), kernel)
            model = (MODELS / f'{kernel}.c').read_text()
            # Outside the helium-order build the source must not compile: it would define the kernel twice.
            self.assertRegex(model, r'#if !defined\(CMSISDSP_HOST_REFERENCE_ORDER_HELIUM\)\n#error')
            self.assertRegex(model, rf'void {kernel}\(')
            self.assertIn(f'"{kernel}"', TEST_C)
        for name in fft.LIBRARY:
            self.assertTrue((REPO / 'Source' / name).is_file(), name)


class Verdict(unittest.TestCase):
    def test_a_pass(self):
        self.assertIsNone(fft.verdict(log(PASS)))

    def test_what_is_not_a_pass(self):
        for lines, said in (((), 'no PASS line'),
                            ((SUMMARIES[0],), 'reported FAIL: arm_cfft_q15'),
                            ((PASS, SUMMARIES[1]), 'reported FAIL: arm_rfft_q15'),
                            (('FAIL: 3 initializations refused',), 'reported FAIL: 3'),
                            ((PASS, PASS), 'no PASS line'),
                            (('PASS: 719 fixed-point FFT cases, 1308160 elements',), 'ran 719 cases'),
                            (('PASS: 720 fixed-point FFT cases, 0 elements',), 'compared no element')):
            with self.subTest(lines=lines):
                self.assertIn(said, fft.verdict(log(*lines)) or '')

    def test_the_control_must_fail_every_case_and_nothing_else(self):
        self.assertIsNone(fft.control_verdict(log(*SUMMARIES)))
        for lines, said in (((*SUMMARIES, PASS), 'reported PASS'),
                            ((), 'failing kernels []'),
                            (SUMMARIES[:3], 'failing kernels'),
                            ((*SUMMARIES, SUMMARIES[0]), 'failing kernels'),
                            ((*SUMMARIES, 'FAIL: 3 initializations refused'), 'unexpected FAIL'),
                            ((*SUMMARIES[:3], SUMMARIES[3].replace('180 of 180', '179 of 180')),
                             'did not fail every case')):
            with self.subTest(lines=lines):
                self.assertIn(said, fft.control_verdict(log(*lines)) or '')


if __name__ == '__main__':
    unittest.main()
