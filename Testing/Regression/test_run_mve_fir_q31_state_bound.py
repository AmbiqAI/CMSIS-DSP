#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case plan and the verdict of run_mve_fir_q31_state_bound.py:
python3 -m unittest Testing/Regression/test_run_mve_fir_q31_state_bound.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_fir_q31_state_bound as bound  # noqa: E402
import run_mve_q31_filter_exact as q31f  # noqa: E402

X, C = q31f.pools()
ROWS = bound.cases(X, C)
PASS = 'PASS: 1440 FIR q31 state-bound cases (helium)'
BOUND = 'FAIL: arm_fir_q31 1160 of 1440 cases touch memory outside the documented buffers'
WRONG = 'FAIL: arm_fir_q31 264 of 1440 cases give a wrong output or state'


class CasePlan(unittest.TestCase):
    def test_every_tap_count_meets_every_block_size_in_both_pools(self):
        self.assertEqual(len(ROWS), 1440)
        pairs = [(r[1], r[3]) for r in ROWS]
        self.assertEqual(sorted(set(pairs)), [(t, n) for t in range(1, 41) for n in bound.SIZES])
        self.assertTrue(all(pairs.count(p) == 2 for p in set(pairs)))
        self.assertEqual({r[4] // q31f.POOL for r in ROWS}, {0, 1})

    def test_block_sizes_cover_the_boundaries(self):
        # zero, one, and either side of one, two, four and eight vectors of four
        for n in (0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 34, 35):
            self.assertIn(n, bound.SIZES)
        self.assertEqual({n % 4 for n in bound.SIZES}, {0, 1, 2, 3})

    def test_every_kernel_path_is_reached(self):
        pairs = {(r[1], r[3]) for r in ROWS}
        for low in range(1, 29, 4):
            self.assertTrue(all((t, n) in pairs for t in range(low, low + 4) for n in (1, 2, 3, 4)))
        # 29-32 taps: the dedicated path takes block sizes of at least 32 that are multiples of four
        self.assertTrue(all((t, 32) in pairs and (t, 33) in pairs and (t, 31) in pairs for t in range(29, 33)))
        self.assertTrue(all((t, n) in pairs for t in (33, 40) for n in (1, 2, 3, 4)))

    def test_rows_stay_inside_their_pool(self):
        for _, taps, _, n, xo, co, out in ROWS:
            self.assertEqual(len(out), 2 * n)
            self.assertEqual(xo // q31f.POOL, (xo + max(2 * n, 1) - 1) // q31f.POOL)
            self.assertEqual(co // q31f.CPOOL, (co + taps - 1) // q31f.CPOOL)

    def test_expected_outputs_are_the_wrapping_64_bit_sum(self):
        for _, taps, _, n, xo, co, out in ROWS[::97]:
            history = [0] * (taps - 1) + X[xo:xo + 2 * n]
            for k, got in enumerate(out):
                acc = sum(C[co + i] * history[k + i] for i in range(taps))
                acc = (acc + 2**63) % 2**64 - 2**63
                self.assertEqual(got, ((acc >> 31) + 2**31) % 2**32 - 2**31)

    def test_zero_length_block_expects_no_output(self):
        self.assertTrue(all(r[6] == [] for r in ROWS if r[3] == 0))
        self.assertEqual(sum(1 for r in ROWS if r[3] == 0), 80)


class Verdict(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_no_failure(self):
        self.assertTrue(bound.verdict(f'boot\n{PASS}\n', 0, 'helium', 1440, False))
        self.assertFalse(bound.verdict(f'{PASS}\n', 0, 'scalar', 1440, False))
        self.assertFalse(bound.verdict(f'{PASS}\n', 0, 'helium', 1439, False))
        self.assertFalse(bound.verdict(f'{PASS}\n', 1, 'helium', 1440, False))
        self.assertFalse(bound.verdict(f'{BOUND}\n{PASS}\n', 0, 'helium', 1440, False))
        self.assertFalse(bound.verdict('', 0, 'helium', 1440, False))

    def test_control_needs_the_bound_failure(self):
        self.assertTrue(bound.verdict(f'{BOUND}\n{WRONG}\n', 0, 'helium', 1440, True))
        self.assertTrue(bound.verdict(f'{BOUND}\r\n', 0, 'helium', 1440, True))
        # wrong outputs alone, a pass, a timeout-like empty log or a fatal line are not the documented failure
        self.assertFalse(bound.verdict(f'{WRONG}\n', 0, 'helium', 1440, True))
        self.assertFalse(bound.verdict(f'{PASS}\n', 0, 'helium', 1440, True))
        self.assertFalse(bound.verdict(f'{BOUND}\n{PASS}\n', 0, 'helium', 1440, True))
        self.assertFalse(bound.verdict('', 0, 'helium', 1440, True))
        self.assertFalse(bound.verdict('FAIL: arm_fir_q31 numTaps=1 blockSize=1 faults outside the guards\n', 0,
                                       'helium', 1440, True))


if __name__ == '__main__':
    unittest.main()
