#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model and case plan of run_mve_biquad_q15_exact.py:
python3 -m unittest Testing/Regression/test_run_mve_biquad_q15_exact.py"""
from collections import Counter
import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_biquad_q15_exact as bq  # noqa: E402

X, C = bq.pools()
ROWS = bq.cases(X, C)
MIN, MAX = -32768, 32767


def one(b0=0, b1=0, b2=0, a1=0, a2=0, slot=0):
    return [b0, slot, b1, b2, a1, a2]


def start_state(row):
    stages, _, _, seeded, _, _, _, so, _ = row
    return X[so:so + 4 * stages] if seeded else [0] * (4 * stages)


class Model(unittest.TestCase):
    def test_shift_truncates_toward_minus_infinity(self):
        self.assertEqual(bq.biquad(one(b0=1), [0x4000, 0x7FFF, -1, MIN], 1, 0, [0] * 4)[0], [0, 0, -1, -1])
        self.assertEqual(bq.biquad(one(b0=3), [0x4000, -0x4000], 1, 0, [0] * 4)[0], [1, -2])

    def test_post_shift_scales_by_a_power_of_two(self):
        self.assertEqual(bq.biquad(one(b0=0x4000), [0x4000, 1, -1], 1, 0, [0] * 4)[0], [0x2000, 0, -1])
        self.assertEqual(bq.biquad(one(b0=0x4000), [0x4000, 1, -1], 1, 1, [0] * 4)[0], [0x4000, 1, -1])
        self.assertEqual(bq.biquad(one(b0=0x4000), [0x4000, 1, -1], 1, 3, [0] * 4)[0], [MAX, 4, -4])

    def test_saturates_to_16_bits(self):
        self.assertEqual(bq.biquad(one(b0=MIN), [MIN, MAX], 1, 0, [0] * 4)[0], [MAX, -32767])
        self.assertEqual(bq.biquad(one(b0=MIN, b1=MIN, b2=MIN), [MAX] * 3, 1, 0, [0] * 4)[0], [-32767, MIN, MIN])
        self.assertEqual(bq.biquad(one(b0=MAX), [MAX, MIN], 1, 13, [0] * 4)[0], [MAX, MIN])

    def test_taps_and_state_order(self):
        # y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] + a1 y[n-1] + a2 y[n-2], coefficients of 0.5 and 0.25.
        out, state = bq.biquad(one(b0=0x4000, b1=0x2000), [0x1000, 0x2000, 0x3000], 1, 0, [0] * 4)
        self.assertEqual(out, [0x0800, 0x1400, 0x2000])
        self.assertEqual(state, [0x3000, 0x2000, 0x2000, 0x1400])
        out, _ = bq.biquad(one(b2=0x4000), [0x1000, 0x2000, 0x3000], 1, 0, [0x0100, 0x0200, 0, 0])
        self.assertEqual(out, [0x0100, 0x0080, 0x0800])
        out, state = bq.biquad(one(b0=0x4000, a1=0x4000, a2=0x2000), [MAX, 0, 0], 1, 0, [0] * 4)
        self.assertEqual(out, [16383, 8191, 8191])
        self.assertEqual(state, [0, 0, 8191, 8191])
        self.assertEqual(bq.biquad(one(a1=0x4000, a2=0x2000), [0], 1, 0, [0, 0, 0x1000, 0x2000])[0], [0x1000])

    def test_zero_slot_is_ignored(self):
        x = X[:16]
        self.assertEqual(bq.biquad(one(b0=1234, b1=-77, a1=999), x, 1, 0, [0] * 4),
                         bq.biquad(one(b0=1234, b1=-77, a1=999, slot=MIN), x, 1, 0, [0] * 4))

    def test_stages_cascade(self):
        c = one(b0=0x2000, b1=0x1000, a1=-0x1000) + one(b0=0x4000, b2=0x4000, a2=0x0800)
        first, s1 = bq.biquad(c[:6], X[:20], 1, 1, [1, 2, 3, 4])
        second, s2 = bq.biquad(c[6:], first, 1, 1, [5, 6, 7, 8])
        self.assertEqual(bq.biquad(c, X[:20], 2, 1, [1, 2, 3, 4, 5, 6, 7, 8]), (second, s1 + s2))

    def test_two_calls_carry_the_state(self):
        for n in (0, 1, 3, 4, 5, 33):
            with self.subTest(n=n):
                c, x, start = C[:18], X[:2 * n], X[70:82]
                first, state = bq.biquad(c, x[:n], 3, 1, start)
                second, final = bq.biquad(c, x[n:], 3, 1, state)
                self.assertEqual(bq.biquad(c, x, 3, 1, start), (first + second, final))

    def test_empty_block_leaves_the_state(self):
        self.assertEqual(bq.biquad(C[:12], [], 2, 0, list(range(1, 9))), ([], list(range(1, 9))))

    def test_wrap_before_saturation_only_beyond_post_shift_13(self):
        # 3 * 2^30 >> 0 does not fit 32 bits: the plain C path wraps it before saturating.
        c, x = one(b0=MIN, b1=MIN, b2=MIN), [MIN] * 3
        self.assertEqual(bq.biquad(c, x, 1, 15, [0] * 4)[0], [MAX, MIN, MIN])
        self.assertEqual(bq.biquad(c, x, 1, 15, [0] * 4, narrow_bits=64)[0], [MAX, MAX, MAX])
        self.assertEqual(bq.biquad(c, x, 1, 13, [0] * 4), bq.biquad(c, x, 1, 13, [0] * 4, narrow_bits=64))


class CasePlan(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(len(ROWS), 684)
        self.assertEqual(Counter(r[0] for r in ROWS), Counter({1: 228, 2: 228, 3: 228}))
        self.assertEqual(set(r[1] for r in ROWS), {0, 1, 3, 13})
        # Every remainder of four below, at and above the Helium kernel's whole-vector threshold of 10.
        self.assertEqual(sorted(set(r[2] for r in ROWS)), list(range(18)) + [33])
        self.assertEqual(set(Counter(r[:3] for r in ROWS).values()), {len(bq.MODES)})

    def test_expected_values_are_the_model(self):
        for row in ROWS:
            stages, shift, n, _, _, xo, co, _, values = row
            self.assertEqual(len(values), 2 * n + 4 * stages)
            out, final = bq.biquad(C[co:co + 6 * stages], X[xo:xo + 2 * n], stages, shift, start_state(row))
            self.assertEqual(values, out + final)

    def test_rows_stay_where_the_sum_fits_32_bits(self):
        # Beyond postShift 13 the plain C path's 32-bit cut and the documented saturation part ways.
        self.assertLessEqual(max(bq.SHIFTS), 13)
        for row in ROWS:
            stages, shift, n, _, _, xo, co, _, values = row
            wide = bq.biquad(C[co:], X[xo:xo + 2 * n], stages, shift, start_state(row), narrow_bits=64)
            self.assertEqual(values, wide[0] + wide[1])

    def test_slots_are_zero_and_pools_hold_the_edges(self):
        self.assertTrue(all(C[i] == 0 for i in range(1, len(C), 6)))
        for mode in range(len(bq.MODES)):
            xs = X[mode * bq.POOL:(mode + 1) * bq.POOL]
            self.assertTrue({MIN, MAX, -1, 0, 1} <= set(xs), bq.MODES[mode])
        self.assertTrue({MIN, MAX, -1, 1} <= set(C))
        self.assertTrue(all(MIN <= v <= MAX for v in X + C))

    def test_rows_saturate_and_do_not(self):
        outputs = [v for r in ROWS for v in r[8][:2 * r[2]]]
        self.assertEqual(len(outputs), sum(2 * r[2] for r in ROWS))
        self.assertGreater(outputs.count(MAX), 500)
        self.assertGreater(outputs.count(MIN), 500)
        self.assertGreater(sum(1 for v in outputs if MIN < v < MAX), 2000)
        # A narrowing that rounds would move these: the sum's discarded bits are at least half an LSB.
        self.assertGreater(self.rounding_sensitive(), 500)

    def rounding_sensitive(self):
        count = 0
        for row in ROWS:
            stages, shift, n, _, _, xo, co, _, values = row
            if stages != 1:
                continue
            b0, _, b1, b2, a1, a2 = C[co:co + 6]
            x1, x2, y1, y2 = start_state(row)
            for v, y in zip(X[xo:xo + 2 * n], values):
                acc = b0 * v + b1 * x1 + b2 * x2 + a1 * y1 + a2 * y2
                count += MIN < y < MAX and (acc >> (14 - shift)) & 1
                x2, x1, y2, y1 = x1, v, y1, y
        return count

    def test_zero_length_rows_start_from_a_nonzero_state(self):
        empty = [r for r in ROWS if r[2] == 0]
        self.assertEqual(len(empty), 36)
        for row in empty:
            self.assertEqual(row[3], 1)
            self.assertEqual(row[8], start_state(row))
            self.assertTrue(any(row[8]))
        self.assertTrue(any(r[3] == 0 for r in ROWS) and any(r[3] == 1 and r[2] > 0 for r in ROWS))

    def test_offsets_stay_inside_the_pools(self):
        for stages, _, n, _, _, xo, co, so, _ in ROWS:
            mode = xo // bq.POOL
            self.assertLessEqual(xo + 2 * n, (mode + 1) * bq.POOL)
            self.assertTrue(mode * bq.POOL <= so and so + 4 * stages <= (mode + 1) * bq.POOL)
            self.assertEqual(co % 6, 0)
            self.assertTrue(mode * 6 * bq.CGROUPS <= co and co + 6 * stages <= (mode + 1) * 6 * bq.CGROUPS)

    def test_header_lists_every_row(self):
        text = bq.header(X, C, ROWS)
        self.assertIn(f'static const bq15_case_t Q15B_CASES[{len(ROWS)}] = {{', text)
        self.assertIn(f'static const q15_t Q15B_EXPECTED[{sum(len(r[8]) for r in ROWS)}] = {{', text)
        self.assertIn(f'static const q15_t Q15B_X[{len(X)}]', text)
        self.assertIn(f'static const q15_t Q15B_C[{len(C)}]', text)


class SuitePatterns(unittest.TestCase):
    """The FilterExactQ15 framework suite reads patterns generated from this model."""

    @classmethod
    def setUpClass(cls):
        testing = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(testing / 'PatternGeneration'))
        import FilterExactQ15
        cls.generator = FilterExactQ15
        cls.folder = testing / 'Patterns/DSP/Filtering/EXACT/FilterExactQ15'

    def test_checked_in_patterns_are_the_model(self):
        self.assertIs(self.generator.model, bq)
        files = self.generator.patterns()
        self.assertEqual(sorted(files), sorted(p.name for p in self.folder.iterdir()))
        for name, text in files.items():
            with self.subTest(name=name):
                self.assertEqual((self.folder / name).read_text(), text)

    def test_rows_and_references(self):
        files = self.generator.patterns()

        def words(name):
            lines = files[name].splitlines()
            values = [int(v, 16) for v in lines[3::2]]
            self.assertEqual(int(lines[1]), len(values))
            return lines[0], values

        kind, configs = words('BiquadConfigs1_u32.txt')
        self.assertEqual((kind, len(configs)), ('W', 7 * len(ROWS)))
        self.assertEqual([tuple(configs[i:i + 7]) for i in range(0, len(configs), 7)],
                         [r[:4] + r[5:8] for r in ROWS])
        kind, refs = words('BiquadRefs1_q15.txt')
        self.assertEqual(kind, 'H')
        self.assertEqual(refs, [v & 0xFFFF for r in ROWS for v in r[8]])
        self.assertEqual(words('Inputs1_q15.txt'), ('H', [v & 0xFFFF for v in X]))
        self.assertEqual(words('Coefs1_q15.txt'), ('H', [v & 0xFFFF for v in C]))

    def test_out_of_range_values_are_refused(self):
        for values, kind in (([32768], 'q15'), ([-32769], 'q15'), ([-1], 'u32'), ([2**32], 'u32')):
            with self.subTest(values=values, kind=kind), self.assertRaises(ValueError):
                self.generator.pattern(values, kind)
        self.assertEqual(self.generator.pattern([-1, 32767], 'q15'), 'H\n2\n// -1\n0xFFFF\n// 32767\n0x7FFF\n')
        self.assertEqual(self.generator.pattern([], 'u32'), 'W\n0\n')


class Control(unittest.TestCase):
    def test_control_drops_only_block_sizes_that_hang_upstream(self):
        rows = bq.control_rows(ROWS)
        kept = [r for r in ROWS if r[2] >= 4]
        self.assertEqual(bq.CONTROL_MIN_SIZE, 4)
        self.assertEqual(sorted(set(r[2] for r in ROWS) - set(r[2] for r in rows)), [0, 1, 2, 3])
        self.assertEqual(len(rows), 540)
        self.assertEqual(min(r[2] for r in rows), 4)
        # The same cases and expected values, minus the zero-length call that the upstream kernel never ends.
        self.assertEqual([r[:4] + r[5:] for r in rows], [r[:4] + r[5:] for r in kept])
        self.assertTrue(all(r[4] == 1 for r in ROWS) and all(r[4] == 0 for r in rows))

    def test_control_line_matches_only_the_read_before_the_input(self):
        import re
        prefix = 'FAIL: arm_biquad_cascade_df1_q15 stages=1 postShift=0 n=4 call 0 accessed memory '
        self.assertTrue(re.fullmatch(bq.CONTROL_LINE, prefix + 'before the start of the input'))
        self.assertFalse(re.fullmatch(bq.CONTROL_LINE, prefix + 'past the end of the input'))
        self.assertFalse(re.fullmatch(bq.CONTROL_LINE, prefix + 'before the start of the output'))

    def test_source_must_be_the_kernel(self):
        common = ['--cmsis-core', 'core', '--cortex-dfp', 'dfp', '--fvp', 'fvp', '--build-dir', 'build']
        for source in ('arm_biquad_cascade_df1_q31.c', str(Path('missing') / 'arm_biquad_cascade_df1_q15.c')):
            with self.subTest(source=source), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    bq.main(common + ['--source', source])
                self.assertEqual(raised.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
