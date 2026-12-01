#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case plan and the verdicts of run_mve_mfcc_tmp_buffer.py:
python3 -m unittest Testing/Regression/test_run_mve_mfcc_tmp_buffer.py"""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_mfcc_tmp_buffer as mfcc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ALL = mfcc.plan()
NO_F16 = mfcc.plan(mfcc.image_types('scalar', False))


def upstream_log(cases, replaced, written=None, nyquist_wrong=None, touched=None):
    """The log of an image whose kernels in replaced are the upstream ones."""
    lines = ['boot']
    for kind in replaced:
        mine = [c for c in cases if mfcc.TYPES[c[0]] == kind]
        if not mine:
            continue
        name = f'arm_mfcc_{kind}'
        w = mfcc.UPSTREAM_WRITTEN[kind] if written is None else written
        lines.append(f'FAIL: {name} fftLen=32 bank=low inputs=noise,alternating touches 32 elements past the '
                     f'documented 32 of pTmp ({w} written)')
        if kind == 'f32':
            lines.append(f"FAIL: {name} fftLen=32 bank=nyquist inputs=noise,alternating call 0: the output is not "
                         "the reference's, or is not finite")
        for n in mfcc.LENGTHS:
            count = len([c for c in mine if c[3] == n])
            lines.append(f'{name} fftLen {n}: {count} of {count} cases; past pTmp up to '
                         f'{n if touched is None else touched} elements touched, {w} written')
        lines.append(f'FAIL: {name} {len(mine)} of {len(mine)} cases touch memory outside the documented buffers')
        if kind == 'f32':
            wrong = len([c for c in mine if mfcc.BANKS[c[1]] == 'nyquist']) if nyquist_wrong is None else nyquist_wrong
            lines.append(f'FAIL: {name} {wrong} of {len(mine)} cases give a wrong output or status')
    return '\r\n'.join(lines) + '\r\n'


class CasePlan(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(ALL), 228)
        self.assertEqual(len(NO_F16), 171)
        self.assertEqual(len(set(ALL)), len(ALL))

    def test_every_kernel_meets_every_length_bank_and_input_pair(self):
        for k in range(len(mfcc.TYPES)):
            mine = {c[1:] for c in ALL if c[0] == k}
            for n in mfcc.LENGTHS:
                banks = (0, 1, 2) if n in mfcc.ARM_LENGTHS else (0, 1)
                self.assertEqual({c for c in mine if c[2] == n},
                                 {(b, i, n) for b in banks for i in range(len(mfcc.INPUTS))})

    def test_lengths_are_those_the_float_mfcc_supports(self):
        self.assertEqual(mfcc.LENGTHS, tuple(32 << i for i in range(8)))
        self.assertEqual(mfcc.BANKS, ('low', 'nyquist', 'arm'))
        # Arm's MFCC suites configure these three lengths (config3, config2, config1 of mfccdata.c).
        self.assertEqual(mfcc.ARM_LENGTHS, (256, 512, 1024))

    def test_arm_gnu_scalar_image_leaves_f16_out(self):
        self.assertEqual(mfcc.image_types('helium', False), mfcc.TYPES)
        self.assertEqual(mfcc.image_types('scalar', True), mfcc.TYPES)
        self.assertEqual(mfcc.image_types('scalar', False), ('f32', 'q31', 'q15'))
        self.assertTrue(all(mfcc.TYPES[c[0]] != 'f16' for c in NO_F16))

    def test_header_rows_match_the_image_enums(self):
        text = mfcc.header(ALL)
        rows = re.findall(r'\{(\d+), (\d+), (\d+), (\d+)\},', text)
        self.assertEqual([tuple(int(v) for v in r) for r in rows], ALL)
        self.assertIn(f'MFCC_CASES[{len(ALL)}]', text)
        image = (REPO / 'Testing/Regression/mve_mfcc_tmp_buffer.c').read_text()
        self.assertIn('enum { K_F32, K_F16, K_Q31, K_Q15, KERNELS };', image)
        self.assertIn('enum { BANK_LOW, BANK_NYQUIST, BANK_ARM, BANKS };', image)
        names = re.search(r'INPUTS_NAME\[\] = \{([^}]*)\}', image).group(1)
        self.assertEqual(tuple(re.findall(r'"([^"]*)"', names)), mfcc.INPUTS)

    def test_sources_exist_and_only_the_float_kernels_are_replaceable(self):
        for source in mfcc.KERNELS + mfcc.LIBRARY + mfcc.TEST_DATA:
            self.assertTrue((REPO / source).is_file(), source)
        self.assertEqual([Path(s).name for s in mfcc.KERNELS], ['arm_mfcc_f32.c', 'arm_mfcc_f16.c'])
        self.assertFalse(set(mfcc.KERNELS) & set(mfcc.LIBRARY))


class Verdicts(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_no_failure(self):
        line = mfcc.pass_line(ALL, 'helium')
        self.assertEqual(line, 'PASS: 228 MFCC buffer cases (helium)')
        self.assertTrue(mfcc.passed(f'boot\r\n{line}\r\n', 0, ALL, 'helium'))
        self.assertFalse(mfcc.passed(f'{line}\n', 0, ALL, 'scalar'))
        self.assertFalse(mfcc.passed(f'{line}\n', 0, NO_F16, 'helium'))
        self.assertFalse(mfcc.passed(f'{line}\n', 1, ALL, 'helium'))
        self.assertFalse(mfcc.passed(f'FAIL: case 0 is invalid\n{line}\n', 0, ALL, 'helium'))
        self.assertFalse(mfcc.passed('', 0, ALL, 'helium'))

    def test_control_accepts_the_upstream_defect(self):
        self.assertIsNone(mfcc.control_verdict(upstream_log(ALL, ['f32', 'f16']), ALL, ['f32', 'f16']))
        self.assertIsNone(mfcc.control_verdict(upstream_log(ALL, ['f32']), ALL, ['f32']))
        self.assertIsNone(mfcc.control_verdict(upstream_log(ALL, ['f16']), ALL, ['f16']))
        # The Arm GNU scalar image has no f16 kernel.
        self.assertIsNone(mfcc.control_verdict(upstream_log(NO_F16, ['f32']), NO_F16, ['f32', 'f16']))

    def test_control_rejects_anything_else(self):
        both = ['f32', 'f16']
        good = upstream_log(ALL, both)
        self.assertIn('PASS', mfcc.control_verdict(good + mfcc.pass_line(ALL, 'helium') + '\n', ALL, both))
        self.assertIsNotNone(mfcc.control_verdict('', ALL, both))
        self.assertIsNotNone(mfcc.control_verdict(upstream_log(ALL, ['f32']), ALL, both))
        self.assertIsNotNone(mfcc.control_verdict(good, ALL, ['f32']))
        self.assertIsNotNone(mfcc.control_verdict(upstream_log(ALL, both, written=1), ALL, both))
        self.assertIsNotNone(mfcc.control_verdict(upstream_log(ALL, both, touched=2), ALL, both))
        self.assertIsNotNone(mfcc.control_verdict(upstream_log(ALL, both, nyquist_wrong=47), ALL, both))
        fault = 'FAIL: arm_mfcc_f32 fftLen=32 bank=low inputs=zero,noise faults before pSrc, address 0x70000000\n'
        self.assertIsNotNone(mfcc.control_verdict(good + fault, ALL, both))
        fixed = 'FAIL: arm_mfcc_q31 3 of 57 cases touch memory outside the documented buffers\n'
        self.assertIsNotNone(mfcc.control_verdict(good + fixed, ALL, both))
        self.assertIn('none of the replaced', mfcc.control_verdict(upstream_log(NO_F16, ['f16']), NO_F16, ['f16']))

    def test_upstream_f32_is_wrong_exactly_with_a_nyquist_bank(self):
        mine = [c for c in ALL if mfcc.TYPES[c[0]] == 'f32']
        nyquist = [c for c in mine if mfcc.BANKS[c[1]] == 'nyquist']
        self.assertEqual((len(mine), len(nyquist)), (57, 24))
        self.assertIn('FAIL: arm_mfcc_f32 24 of 57 cases give a wrong output or status',
                      upstream_log(ALL, ['f32']))


if __name__ == '__main__':
    unittest.main()
