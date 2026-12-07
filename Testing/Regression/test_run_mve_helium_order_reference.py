#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case count, the kernel list and the verdicts of run_mve_helium_order_reference.py:
python3 -m unittest Testing/Regression/test_run_mve_helium_order_reference.py"""
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import fvp_ci_plan as plan  # noqa: E402
import run_mve_fixed_fft_reference as fft  # noqa: E402
import run_mve_helium_order_reference as ho  # noqa: E402

TEST_C = (HERE / 'mve_helium_order_reference.c').read_text()
HOST_REFERENCE = (REPO / 'Testing/hct/host_reference/CMakeLists.txt').read_text()
HCT_TARGET = (REPO / 'Testing/hct/target/CMakeLists.txt').read_text()
MODELS = REPO / 'Testing/hct/host_reference/helium_order'
PASS = f'PASS: {ho.CASES} helium-order cases, 34964 elements'
SUMMARIES = [f'FAIL: {kernel} 3 of 90 cases (7 of 900 elements)' for _, kernel in ho.KERNELS]


def log(*lines):
    return '\n'.join(('telnetterminal0: Listening for serial connection on port 5000', '', *lines,
                      'Info: /OSCI/SystemC: Simulation stopped by user.')) + '\n'


class Plan(unittest.TestCase):
    def test_the_case_count_is_the_image_loops(self):
        self.assertEqual(int(re.search(r'#define SEEDS (\d+)U', TEST_C).group(1)), ho.SEEDS)
        self.assertEqual(int(re.search(r'#define TINY_PASSES (\d+)U', TEST_C).group(1)), ho.TINY_PASSES)
        self.assertIn('seed < SEEDS + TINY_PASSES', TEST_C)
        lengths = re.search(r'lengths\[\] = \{([^}]*)\}', TEST_C).group(1).split(',')
        shapes = re.findall(r'\{\d+U, \d+U, \d+U\}', re.search(r'shapes\[\]\[3\] = \{(.*?)\};', TEST_C).group(1))
        extra_vec = len(re.findall(r'^        mat_vec_mult\(&tallies\[1\], \d+U, \d+U\);', TEST_C, re.M))
        filters = re.findall(r'\{\w+, \w+\}', re.search(r'filters\[\]\[2\] = \{(.*?)\};', TEST_C).group(1))
        self.assertIn('for (i = 1U; i <= 24U; i++)', TEST_C)
        self.assertIn('for (i = 1U; i <= 9U; i++)', TEST_C)
        self.assertIn('for (j = 1U; j <= 13U; j++)', TEST_C)
        self.assertEqual(len(re.findall(r'<= 6U; [ijk]\+\+\)', TEST_C)), 3)
        self.assertIn('if (i * j * k != 1U)', TEST_C)
        self.assertEqual(int(re.search(r'#define MAX_STAGES (\d+)U', TEST_C).group(1)), 8)
        self.assertIn('for (i = 1U; i <= MAX_STAGES; i++)', TEST_C)
        self.assertIn('for (j = 1U; j <= 20U; j++)', TEST_C)
        per_seed = ((24 + len(lengths)) + (9 * 13 + extra_vec) + (6 ** 3 - 1 + len(shapes))
                    + (8 * 20 + len(filters)))
        self.assertEqual(ho.CASES, (ho.SEEDS + ho.TINY_PASSES) * per_seed)
        self.assertEqual(ho.CASES, 2136)

    def test_the_largest_case_fits_the_image_buffers(self):
        max_dim = int(re.search(r'#define MAX_DIM (\d+)U', TEST_C).group(1))
        max_samples = int(re.search(r'#define MAX_SAMPLES (\d+)U', TEST_C).group(1))
        dims = [int(d) for d in re.findall(r'(\d+)U', re.search(r'shapes\[\]\[3\] = \{(.*?)\};', TEST_C).group(1))]
        dims += [int(d) for line in re.findall(r'mat_vec_mult\(&tallies\[1\], (\d+)U, (\d+)U\)', TEST_C) for d in line]
        self.assertEqual(max(dims), max_dim)
        self.assertLessEqual(2 * max_samples, 2 * max_dim * max_dim)
        self.assertIn('{MAX_STAGES, MAX_SAMPLES}', TEST_C)

    def test_the_kernels_are_the_ones_the_host_reference_replaces(self):
        listed = re.search(r'set\(HOST_REFERENCE_HELIUM_ORDER_KERNELS\s+([^)]*)\)', HOST_REFERENCE).group(1).split()
        self.assertEqual(sorted(listed), sorted(f'{family}/{kernel}' for family, kernel in ho.KERNELS + fft.KERNELS))
        self.assertEqual(sorted(plan.HELIUM_ORDER),
                         sorted(f'Source/{family}/{kernel}.c' for family, kernel in ho.KERNELS))
        self.assertEqual(sorted(p.name for p in MODELS.glob('*.c')), sorted(f'{k}.c' for _, k in ho.KERNELS + fft.KERNELS))
        for family, kernel in ho.KERNELS + ho.SUPPORT:
            self.assertTrue((REPO / 'Source' / family / f'{kernel}.c').is_file(), kernel)
        self.assertIn('arm_biquad_cascade_df1_mve_init_f32(', TEST_C)
        for family, kernel in ho.KERNELS:
            self.assertTrue((REPO / 'Source' / family / f'{kernel}.c').is_file(), kernel)
            model = (MODELS / f'{kernel}.c').read_text()
            # Outside the helium-order build the source must not compile: it would define the kernel twice.
            self.assertRegex(model, r'#if !defined\(CMSISDSP_HOST_REFERENCE_ORDER_HELIUM\)\n#error')
            self.assertRegex(model, rf'\b{kernel}\(')
            self.assertIn(f'helium_order_{kernel}(', TEST_C)

    def test_the_builds_are_the_ones_the_sources_stand_for(self):
        # The kernels as hct builds the library (Testing/hct/target), the sources as the host reference does.
        self.assertIn('-fno-associative-math', HCT_TARGET)
        self.assertIn("'-ffast-math', '-fno-associative-math'", (HERE / 'run_mve_helium_order_reference.py').read_text())
        for is_clang in (False, True):
            flags = ho.model_flags(is_clang)
            self.assertIn('-fno-fast-math', flags)
            self.assertIn('-ffp-contract=fast', flags)
            self.assertFalse([f for f in flags if 'fast-math' in f and f != '-fno-fast-math'])
        for flag in ho.MODEL_FLAGS:
            self.assertIn(flag, HOST_REFERENCE)


class Verdict(unittest.TestCase):
    def test_a_pass(self):
        self.assertIsNone(ho.verdict(log(PASS)))

    def test_what_is_not_a_pass(self):
        for lines, said in (((), 'no PASS line'),
                            ((SUMMARIES[0],), 'reported FAIL: arm_cmplx_mult_cmplx_f32'),
                            ((PASS, SUMMARIES[1]), 'reported FAIL: arm_mat_vec_mult_f32'),
                            ((PASS, 'FAIL: the model called the plain C kernel 2 times'), 'reported FAIL: the model'),
                            ((PASS, PASS), 'no PASS line'),
                            (('PASS: 2136 helium-order cases',), 'no PASS line'),
                            ((f'PASS: {ho.CASES - 1} helium-order cases, 34964 elements',), 'ran 2135 cases'),
                            ((f'PASS: {ho.CASES} helium-order cases, 0 elements',), 'compared no element'),
                            ((f'  {PASS} trailing',), 'no PASS line')):
            with self.subTest(lines=lines):
                reason = ho.verdict(log(*lines))
                self.assertIsNotNone(reason)
                self.assertIn(said, reason)

    def test_the_control_must_fail_every_kernel_and_nothing_else(self):
        self.assertIsNone(ho.control_verdict(log(*SUMMARIES)))
        self.assertIsNone(ho.control_verdict(log('  arm_mat_vec_mult_f32 3x5x0 [1] helium 0x1 model 0x2', *SUMMARIES)))
        for lines, said in (((*SUMMARIES, PASS), 'reported PASS'),
                            ((), 'failing kernels []'),
                            (SUMMARIES[:2], 'failing kernels'),
                            ((*SUMMARIES, SUMMARIES[0]), 'failing kernels'),
                            ((*SUMMARIES, 'FAIL: arm_mat_cmplx_mult_f32 2x2x2 status'), 'unexpected FAIL lines'),
                            ((*SUMMARIES, 'FAIL: the model called the plain C kernel 1 times'), 'unexpected FAIL'),
                            ((*SUMMARIES[:3], 'FAIL: arm_biquad_cascade_df1_f32 0 of 90 cases (0 of 900 elements)'),
                             'failed no case'),
                            ((*SUMMARIES[:3], 'FAIL: arm_other_f32 3 of 90 cases (7 of 900 elements)'),
                             'failing kernels')):
            with self.subTest(lines=lines):
                reason = ho.control_verdict(log(*lines))
                self.assertIsNotNone(reason)
                self.assertIn(said, reason)


if __name__ == '__main__':
    unittest.main()
