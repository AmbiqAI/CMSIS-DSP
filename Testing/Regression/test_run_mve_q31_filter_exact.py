#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case plan of run_mve_q31_filter_exact.py:
python3 -m unittest Testing/Regression/test_run_mve_q31_filter_exact.py"""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_q31_filter_exact as q31f  # noqa: E402

BIQUAD = 3
ALL = {Path(k).name for k in q31f.KERNELS}
ROWS = q31f.cases(*q31f.pools())


def biquad_sizes(rows):
    return Counter(r[3] for r in rows if r[0] == BIQUAD)


class CasePlan(unittest.TestCase):
    def test_positive_run_covers_biquad_block_size_one(self):
        self.assertEqual(len(ROWS), 1846)
        self.assertEqual(min(biquad_sizes(ROWS)), 1)

    def test_control_without_the_biquad_keeps_every_case(self):
        self.assertEqual(q31f.control_rows(ROWS, ALL - {'arm_biquad_cascade_df1_q31.c'}), ROWS)
        self.assertEqual(q31f.control_rows(ROWS, set()), ROWS)

    def test_control_with_the_biquad_drops_only_block_sizes_that_hang_upstream(self):
        rows = q31f.control_rows(ROWS, ALL)
        dropped = [r for r in ROWS if r not in rows]
        self.assertTrue(dropped)
        self.assertTrue(all(r[0] == BIQUAD and r[3] < q31f.CONTROL_MIN_BIQ_SIZE for r in dropped))
        self.assertEqual(q31f.CONTROL_MIN_BIQ_SIZE, 2)
        self.assertEqual(len(rows), 1828)
        self.assertEqual([r for r in ROWS if r in rows], rows)

    def test_control_still_runs_every_kernel(self):
        # The control requires a failure from each replaced kernel, so none may lose all of its cases.
        rows = q31f.control_rows(ROWS, ALL)
        self.assertEqual(set(r[0] for r in rows), set(range(len(q31f.KERNELS))))
        sizes = biquad_sizes(rows)
        self.assertEqual(min(sizes), 2)
        self.assertEqual(sizes, Counter({n: c for n, c in biquad_sizes(ROWS).items() if n >= 2}))


if __name__ == '__main__':
    unittest.main()
