#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model and case plan of run_mve_fir_q15_q7_exact.py:
python3 -m unittest Testing/Regression/test_run_mve_fir_q15_q7_exact.py"""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_fir_q15_q7_exact as firq  # noqa: E402

Q15, Q7 = 0, 1
POOLS = [firq.pools(k) for k in (Q15, Q7)]
ROWS = firq.cases(POOLS)


class Model(unittest.TestCase):
    def test_shift_truncates_toward_minus_infinity(self):
        self.assertEqual(firq.fir(Q15, [-1, 0], [1, 1], 2, 1), [0, -1])
        self.assertEqual(firq.fir(Q7, [-1], [1, 127], 1, 1), [-1, -1])
        self.assertEqual(firq.fir(Q7, [1], [127, -128], 1, 1), [0, -1])

    def test_saturation_limits(self):
        self.assertEqual(firq.fir(Q15, [0, -32768], [0, -32768], 2, 1), [0, 32767])
        self.assertEqual(firq.fir(Q15, [0, 32767], [0, 32767], 2, 1), [0, 32766])
        self.assertEqual(firq.fir(Q15, [32767, 32767], [-32768, -32768], 2, 1), [-32767, -32768])
        self.assertEqual(firq.fir(Q7, [-128], [-128, 127], 1, 1), [127, -127])
        self.assertEqual(firq.fir(Q7, [127, 127], [-128, -128], 2, 1), [-127, -128])
        self.assertEqual(firq.fir(Q7, [-128] * 4, [-128] * 4 + [127] * 4, 4, 4), [127] * 5 + [2, -128, -128])

    def test_coefficients_are_stored_last_tap_first(self):
        # pCoeffs[numTaps - 1] multiplies the newest sample.
        self.assertEqual(firq.fir(Q7, [0, 0, 64], [100, 0, 0, 0, 0, 0], 3, 3), [50, 0, 0, 0, 0, 0])
        self.assertEqual(firq.fir(Q7, [64, 0, 0], [100, 0, 0, 0, 0, 0], 3, 3), [0, 0, 50, 0, 0, 0])

    def test_two_calls_are_one_stream(self):
        c, x = POOLS[Q15][1][0], POOLS[Q15][0][0]
        for taps, n in ((2, 1), (8, 3), (34, 5), (40, 4)):
            whole = firq.fir(Q15, c, x, taps, 2 * n)[:2 * n]
            self.assertEqual(firq.fir(Q15, c, x, taps, n), whole)

    def test_an_odd_q15_count_has_a_zero_last_coefficient(self):
        self.assertEqual(firq.coefficients(Q15, [5, 6, 7, 8], 3), [5, 6, 0])
        self.assertEqual(firq.coefficients(Q15, [5, 6, 7, 8], 4), [5, 6, 7, 8])
        self.assertEqual(firq.coefficients(Q7, [5, 6, 7, 8], 3), [5, 6, 7])
        # The plain C path multiplies numTaps >> 1 pairs, so the newest sample has no weight in an odd count.
        self.assertEqual(firq.fir(Q15, [0, 0, 16384], [1000, 0], 3, 1), [0, 0])
        self.assertEqual(firq.fir(Q15, [0, 16384, 0, 0], [1000, 0, 0, 0], 4, 2), [0, 0, 500, 0])

    def test_pools_fit_their_types_and_hold_the_extremes(self):
        for kernel, (_, bits, _, _, fine) in enumerate(firq.KERNELS):
            low, high = -2**(bits - 1), 2**(bits - 1) - 1
            x, c = POOLS[kernel]
            self.assertEqual([len(p) for p in x + c], [firq.XPOOL] * 2 + [firq.CPOOL] * 3)
            for pool in x + c:
                self.assertTrue(all(low <= v <= high for v in pool))
            self.assertTrue({low, high} <= set(x[0]) and {low, high} <= set(c[1]))
            self.assertTrue(all(abs(v) <= fine for v in c[0]))
            self.assertTrue(all(v in firq.boundary(bits) for v in x[1] + c[2]))


class CasePlan(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(ROWS), 5814)
        self.assertEqual([sum(r[0] == k for r in ROWS) for k in (Q15, Q7)], [2312, 3502])

    def test_fine_mode_runs_every_tap_count_at_every_size(self):
        for kernel, (_, _, _, max_taps, _) in enumerate(firq.KERNELS):
            seen = {(r[2], r[3]) for r in ROWS if r[0] == kernel and r[1] == 0}
            self.assertEqual(seen, {(t, n) for t in range(1, max_taps + 1) for n in firq.SIZES})

    def test_sizes_reach_every_remainder_and_the_requested_ranges(self):
        self.assertTrue(set(range(1, 10)) | {15, 16, 17} | set(range(31, 36)) <= set(firq.SIZES))
        self.assertEqual({n % 4 for n in firq.SIZES}, {0, 1, 2, 3})

    def test_general_paths_get_every_tail_and_several_vector_counts(self):
        for kernel, (_, _, lanes, max_taps, _) in enumerate(firq.KERNELS):
            general = range(4 * lanes + 1, max_taps + 1)
            self.assertEqual({t % lanes for t in general}, set(range(lanes)))
            self.assertGreaterEqual(len({(t + lanes - 1) // lanes for t in general}), 6)
            for mode in (1, 2):
                extra = {r[2] for r in ROWS if r[0] == kernel and r[1] == mode}
                self.assertEqual(extra, set(firq.EXTRA_TAPS[kernel]))
                self.assertTrue(any(t > 4 * lanes for t in extra) and any(t <= lanes for t in extra))

    def test_rows_fit_the_pools_and_the_image(self):
        for kernel, mode, taps, n, xo, co, expected in ROWS:
            self.assertLessEqual(xo + 2 * n, firq.XPOOL)
            self.assertLessEqual(co + taps, firq.CPOOL)
            self.assertEqual(len(expected), 2 * n)
            self.assertTrue(taps <= 255 and n <= 255 and mode < len(firq.MODES))

    def test_every_mode_has_saturated_and_unsaturated_outputs(self):
        for kernel, (_, bits, _, _, _) in enumerate(firq.KERNELS):
            limits = {-2**(bits - 1), 2**(bits - 1) - 1}
            for mode in range(len(firq.MODES)):
                outputs = [v for r in ROWS if r[0] == kernel and r[1] == mode for v in r[6]]
                saturated = sum(v in limits for v in outputs)
                self.assertTrue(0 < saturated < len(outputs), (kernel, mode))
            fine = [v for r in ROWS if r[0] == kernel and r[1] == 0 for v in r[6]]
            self.assertLess(sum(v in limits for v in fine), len(fine) // 100)


class Header(unittest.TestCase):
    def test_tables_match_the_rows(self):
        text = firq.header(POOLS, ROWS)
        self.assertIn(f'static const firq_case_t FIRQ_CASES[{len(ROWS)}] = {{', text)
        for kernel, tag in ((Q15, 'Q15'), (Q7, 'Q7')):
            outputs = sum(len(r[6]) for r in ROWS if r[0] == kernel)
            self.assertIn(f'FIRQ_{tag}_EXPECTED[{outputs}] = {{', text)
            self.assertIn(f'FIRQ_{tag}_X[2][{firq.XPOOL}] = {{', text)
            self.assertIn(f'FIRQ_{tag}_C[3][{firq.CPOOL}] = {{', text)
        table = re.findall(r'^    \{(\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\},$', text, re.M)
        self.assertEqual([tuple(map(int, row)) for row in table], [r[:6] for r in ROWS])

    def test_negative_values_are_written_in_the_width_of_their_type(self):
        text = firq.header(POOLS, ROWS)
        self.assertIn('(q15_t)0x8000', text)
        self.assertIn('(q7_t)0x80', text)
        self.assertNotRegex(text, r'\(q7_t\)0x[0-9A-F]{3}')
        self.assertNotRegex(text, r'\(q15_t\)0x[0-9A-F]{5}')


if __name__ == '__main__':
    unittest.main()
