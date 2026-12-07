#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case list and verdict of run_filter_zero_length.py:
python3 -m unittest Testing/Regression/test_run_filter_zero_length.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_filter_zero_length as runner  # noqa: E402

FI = Path(__file__).resolve().parents[2] / 'Source/FilteringFunctions'


class Cases(unittest.TestCase):
    def test_every_file_exists_and_is_built_once(self):
        files = runner.kernels(True) + runner.INITS + runner.INITS_F16
        self.assertEqual(len(files), len(set(files)))
        for f in files:
            self.assertTrue((FI / f).is_file(), f)

    def test_case_names(self):
        for f16 in (False, True):
            names = runner.cases(f16)
            self.assertEqual(len(names), len(set(names)))
            process = len(runner.PROCESS) + (len(runner.PROCESS_F16) if f16 else 0)
            voids = len(runner.VOID_INITS) + int(f16)
            self.assertEqual(len(names), process * len(runner.BLOCKS) + voids + len(runner.STATUS_INITS))
            self.assertEqual(any('f16' in n for n in names), f16)
            for n in names:
                self.assertTrue((FI / runner.file_of(n.split()[0])).is_file(), n)
        self.assertEqual(runner.file_of('fir_decimate_init_q15'), 'arm_fir_decimate_init_q15.c')
        self.assertEqual(runner.file_of('cas_df1_32x64_q31'), 'arm_biquad_cascade_df1_32x64_q31.c')


class Verdict(unittest.TestCase):
    def test_pass(self):
        line = f'PASS: {len(runner.cases(True))} zero-length filter cases (helium_unroll)'
        self.assertTrue(runner.verdict('helium_unroll', True, f'boot\n{line}\r\n', 0))
        self.assertFalse(runner.verdict('helium_unroll', True, line, 1))
        self.assertFalse(runner.verdict('autovec', True, line, 0))
        self.assertFalse(runner.verdict('helium_unroll', False, line, 0))
        self.assertFalse(runner.verdict('helium_unroll', True, '', 0))
        self.assertFalse(runner.verdict('helium_unroll', True, f'FAIL: fir_f32 blockSize=4 (timed out)\n{line}', 0))

    def test_control_needs_exactly_the_cases_of_the_replaced_files(self):
        replaced = {'arm_fir_f32.c', 'arm_fir_init_f32.c'}
        fails = ['FAIL: fir_f32 blockSize=4 (faulted)', 'FAIL: fir_f32 blockSize=17 (timed out)',
                 'FAIL: fir_init_f32 blockSize=0 (wrote to its buffers)']
        log = '\n'.join(fails + ['FAIL: 3 zero-length filter cases (plain_c)'])
        self.assertTrue(runner.verdict('plain_c', False, log, 0, replaced))
        self.assertFalse(runner.verdict('plain_c', False, log, 0, {'arm_fir_f32.c'}))
        self.assertFalse(runner.verdict('plain_c', False, log, 0))
        self.assertFalse(runner.verdict('dsp_unroll', False, log, 0, replaced))
        short = '\n'.join(fails[1:] + ['FAIL: 2 zero-length filter cases (plain_c)'])
        self.assertFalse(runner.verdict('plain_c', False, short, 0, replaced))
        status = runner.expected('plain_c', False, {'arm_fir_decimate_init_f32.c'})
        self.assertEqual(status, ['FAIL: fir_decimate_init_f32 blockSize=4',
                                  'FAIL: 1 zero-length filter cases (plain_c)'])


if __name__ == '__main__':
    unittest.main()
