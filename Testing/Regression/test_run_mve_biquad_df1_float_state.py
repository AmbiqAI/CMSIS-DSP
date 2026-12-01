#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case plan and the control model of run_mve_biquad_df1_float_state.py:
python3 -m unittest Testing/Regression/test_run_mve_biquad_df1_float_state.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_biquad_df1_float_state as bq  # noqa: E402

CASES, REFERENCES = bq.plan()
NAMES = [name for name, _ in bq.SPLITS]
F32, F16 = 0, 1


def state_line(kind, case):
    return (f'FAIL: arm_biquad_cascade_df1_{bq.TYPES[case[0]]} set={case[1]} stages={case[2]} '
            f'split={NAMES[case[3]]} {kind}: detail')


def upstream_log(cases, replaced=(F32, F16), stream=('ones', 'mixed', 'zeros')):
    failing = sorted(c for c in bq.upstream_state_failures(cases) if c[0] in replaced)
    lines = [state_line('state', c) for c in failing]
    lines += [state_line('stream', c) for c in failing if NAMES[c[3]] in stream]
    for t in replaced:
        count = len([c for c in failing if c[0] == t])
        lines.append(f'FAIL: arm_biquad_cascade_df1_{bq.TYPES[t]} {count} of 90 cases')
    return '\n'.join(lines) + '\n'


class CasePlan(unittest.TestCase):
    def test_case_count_and_order(self):
        self.assertEqual(len(CASES), 180)
        self.assertEqual(len(set(CASES)), 180)
        self.assertEqual(len(REFERENCES), 12)
        self.assertEqual({c[0] for c in CASES}, {F32, F16})
        self.assertEqual({c[2] for c in CASES}, {1, 2, 3})
        # The image compares every split with the one-block output it computed just before.
        for i in range(0, len(CASES), len(bq.SPLITS)):
            group = CASES[i:i + len(bq.SPLITS)]
            self.assertEqual([c[3] for c in group], list(range(len(bq.SPLITS))))
            self.assertEqual(len({c[:3] for c in group}), 1)
        self.assertEqual(bq.sizes(bq.SPLITS[0][1]), [bq.N])

    def test_scalar_arm_gnu_image_runs_the_f32_kernel_only(self):
        self.assertEqual(bq.image_types('helium', False), ('f32', 'f16'))
        self.assertEqual(bq.image_types('helium', True), ('f32', 'f16'))
        self.assertEqual(bq.image_types('scalar', True), ('f32', 'f16'))
        self.assertEqual(bq.image_types('scalar', False), ('f32',))
        cases, references = bq.plan(('f32',))
        self.assertEqual(cases, [c for c in CASES if c[0] == F32])
        self.assertEqual(references, {k: v for k, v in REFERENCES.items() if k[0] == F32})
        self.assertIn('static const bq_case_t BQ_CASES[90] = {\n', bq.header(cases, references))
        self.assertEqual(bq.plan(('f16',))[0], [c for c in CASES if c[0] == F16])

    def test_every_split_covers_the_stream(self):
        for name, pattern in bq.SPLITS:
            with self.subTest(split=name):
                self.assertEqual(sum(bq.sizes(pattern)), bq.N)

    def test_block_sizes_cover_the_lane_boundaries(self):
        used = {n for _, pattern in bq.SPLITS for n in bq.sizes(pattern)}
        # 0, 1, and one below, at and above the 4-lane (f32) and 8-lane (f16) vectors, with every remainder.
        self.assertTrue({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, bq.N} <= used)
        self.assertEqual({n % 8 for n in used}, set(range(8)))
        self.assertEqual(bq.sizes(dict(bq.SPLITS)['ones']), [1] * bq.N)
        self.assertEqual(bq.sizes(dict(bq.SPLITS)['fives'])[:2], [5, 5])
        self.assertEqual(bq.sizes(dict(bq.SPLITS)['nines'])[:2], [9, 9])
        self.assertEqual(bq.sizes(dict(bq.SPLITS)['zeros'])[0], 0)
        self.assertEqual(bq.sizes(dict(bq.SPLITS)['zeros'])[-1], 0)

    def test_split_that_does_not_cover_the_stream_is_refused(self):
        saved = bq.SPLITS
        try:
            for bad in ((-1, bq.N + 1), (bq.N + 1,), (0,), ()):
                bq.SPLITS = saved + (('bad', bad),)
                with self.assertRaises(ValueError):
                    bq.plan()
            bq.SPLITS = (('ones', (1,)),) + saved
            with self.assertRaises(ValueError):
                bq.plan()
        finally:
            bq.SPLITS = saved

    def test_sections_are_stable_with_b2_and_inputs_are_not_small(self):
        for kind in bq.TYPES:
            for group in bq.coefficients(kind):
                self.assertEqual(len(group), bq.MAX_STAGES)
                for b0, b1, b2, a1, a2 in group:
                    self.assertGreaterEqual(abs(b2), 0.125)
                    self.assertTrue(abs(a2) < 1 and abs(a1) < 1 - a2)
            x = bq.inputs(kind)
            self.assertEqual(len(x), bq.N)
            self.assertTrue(all(2.0 <= v <= 4.0 for v in x))
            self.assertEqual([bq.rounded(v, kind) for v in x], x)

    def test_unstable_or_b2_free_section_is_refused(self):
        saved = bq.SETS
        try:
            for bad in ((0.5, 0.25, 0.0, 0.5, -0.25), (0.5, 0.25, 0.375, 1.5, -0.25), (0.5, 0.25, 0.375, 0.5, -1.0)):
                bq.SETS = ((bad,) + saved[0][1:], saved[1])
                with self.assertRaises(ValueError):
                    bq.plan()
        finally:
            bq.SETS = saved

    def test_reference_too_close_to_zero_is_refused(self):
        saved = bq.MIN_REFERENCE
        try:
            bq.MIN_REFERENCE = 1.0
            with self.assertRaises(ValueError):
                bq.plan()
        finally:
            bq.MIN_REFERENCE = saved
        self.assertGreaterEqual(min(abs(r) for ref in REFERENCES.values() for r in ref), bq.MIN_REFERENCE)


class Model(unittest.TestCase):
    def test_difference_equation(self):
        # y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] + a1 y[n-1] + a2 y[n-2]
        stage = (0.5, 0.25, 0.125, 0.5, -0.25)
        self.assertEqual(bq.df1([stage], [1.0, 0.0, 0.0, 0.0]), [0.5, 0.5, 0.25, 0.0])
        self.assertEqual(bq.df1([stage, (1.0, 0.0, 1.0, 0.0, 0.0)], [1.0, 0.0, 0.0, 0.0]), [0.5, 0.5, 0.75, 0.5])

    def test_reference_does_not_depend_on_the_split(self):
        x = bq.inputs('f32')
        stages = bq.coefficients('f32')[1]
        for name, pattern in bq.SPLITS:
            self.assertEqual(bq.df1(stages, x, bq.sizes(pattern)), bq.df1(stages, x), name)

    def test_bounds_are_arms(self):
        self.assertEqual(bq.BOUNDS, {'f32': {'snr_db': 94.0, 'abs': 0.0, 'rel': 2.0e-4},
                                     'f16': {'snr_db': 27.0, 'abs': 1.0e-1, 'rel': 5.0e-2}})
        self.assertTrue(bq.within('f32', 1.0001, 1.0) and not bq.within('f32', 1.0003, 1.0))
        self.assertTrue(bq.within('f16', 1.14, 1.0) and not bq.within('f16', 1.16, 1.0))
        self.assertFalse(bq.within('f16', 1.0, 1.16))
        self.assertFalse(bq.within('f32', float('nan'), 1.0))
        text = bq.header(CASES, REFERENCES)
        for line in ('#define BQ_F32_REL 0.0002', '#define BQ_F32_ABS 0.0', '#define BQ_F16_REL 0.05',
                     '#define BQ_F16_ABS 0.1', '#define BQ_F32_SNR_RATIO 2511886431.509582',
                     '#define BQ_F16_SNR_RATIO 501.18723362727246'):
            self.assertIn(line + '\n', text)

    def test_bounds_tell_the_defect_from_rounding(self):
        # Storing 0 as x[n-2] after each 1-sample call puts a stream of 1-sample calls far outside both bounds.
        ones = bq.sizes(dict(bq.SPLITS)['ones'])
        for (t, g, stages), ref in REFERENCES.items():
            kind = bq.TYPES[t]
            got = bq.df1(bq.coefficients(kind)[g][:stages], bq.inputs(kind), ones, short_block_defect=True)
            with self.subTest(kind=kind, set=g, stages=stages):
                self.assertFalse(bq.snr_ok(kind, got, ref))
                outside = sum(not bq.within(kind, a, b) for a, b in zip(got, ref))
                self.assertGreaterEqual(outside, bq.N - 3)
                self.assertTrue(bq.snr_ok(kind, bq.df1(bq.coefficients(kind)[g][:stages], bq.inputs(kind), ones),
                                          ref))

    def test_header_tables(self):
        text = bq.header(CASES, REFERENCES)
        self.assertIn('static const bq_case_t BQ_CASES[180] = {\n    {0, 0, 1, 0, 0},\n', text)
        self.assertIn(f'static const double BQ_REF[{12 * bq.N}] = {{\n', text)
        self.assertIn('{"ones", 1, 48},', text)
        self.assertIn(f'0x{bq.bits(0.5, "f32"):08X}U, 0x{bq.bits(0.25, "f32"):08X}U', text)
        self.assertEqual(bq.bits(1.0, 'f16'), 0x3C00)
        self.assertEqual(bq.bits(1.0, 'f32'), 0x3F800000)


class Control(unittest.TestCase):
    def test_upstream_fails_only_one_sample_calls_after_the_first_sample(self):
        failing = bq.upstream_state_failures(CASES)
        self.assertEqual({NAMES[c[3]] for c in failing}, {'ones', 'rest_then_one', 'mixed', 'zeros'})
        self.assertEqual(len(failing), 48)
        self.assertEqual(len([c for c in failing if c[0] == F16]), 24)
        # A 1-sample call on the zeroed state is right upstream, and so is a remainder of 1 after a vector loop.
        for name in ('one_then_rest', 'fives', 'nines', 'seventeens', 'whole'):
            self.assertNotIn(name, {NAMES[c[3]] for c in failing})

    def test_failure_lines_are_parsed(self):
        log = upstream_log(CASES)
        stray = 'FAIL: arm_biquad_cascade_df1_f32 set=0 stages=1 split=nosuch state: x'
        found, other = bq.failures(log + stray + '\n')
        self.assertEqual(found['state'], bq.upstream_state_failures(CASES))
        self.assertEqual({NAMES[c[3]] for c in found['stream']}, {'ones', 'mixed', 'zeros'})
        self.assertEqual(other, ['FAIL: arm_biquad_cascade_df1_f32 24 of 90 cases',
                                 'FAIL: arm_biquad_cascade_df1_f16 24 of 90 cases', stray])
        self.assertEqual(bq.failures('PASS: 180 biquad DF1 float state cases (helium)\n'), ({}, []))

    def test_upstream_log_is_accepted(self):
        self.assertIsNone(bq.control_verdict(upstream_log(CASES), CASES, {F32, F16}))
        self.assertIsNone(bq.control_verdict(upstream_log(CASES, stream=('ones',)), CASES, {F32, F16}))
        self.assertIsNone(bq.control_verdict(upstream_log(CASES, replaced=(F16,)), CASES, {F16}))

    def test_other_logs_are_refused(self):
        log = upstream_log(CASES)
        both = {F32, F16}
        self.assertIsNotNone(bq.control_verdict('', CASES, both))
        self.assertIsNotNone(bq.control_verdict('PASS: 180 biquad DF1 float state cases (helium)\n', CASES, both))
        self.assertIsNotNone(bq.control_verdict(log + 'PASS: x\n', CASES, both))
        # Only one of the two replaced kernels fails.
        self.assertIsNotNone(bq.control_verdict(upstream_log(CASES, replaced=(F32,)), CASES, both))
        # A kernel that was not replaced fails.
        self.assertIsNotNone(bq.control_verdict(log, CASES, {F32}))
        # A case the defect does not reach fails, or one it reaches passes.
        extra = state_line('state', (F32, 0, 1, NAMES.index('fives')))
        self.assertIsNotNone(bq.control_verdict(log + extra + '\n', CASES, both))
        first = log.splitlines()[0]
        self.assertIsNotNone(bq.control_verdict(log.replace(first + '\n', '', 1), CASES, both))
        # The stream of 1-sample calls stays within the bounds, or a stream fails where the state did not.
        self.assertIsNotNone(bq.control_verdict(upstream_log(CASES, stream=('mixed', 'zeros')), CASES, both))
        stray = state_line('stream', (F16, 1, 2, NAMES.index('eights')))
        self.assertIsNotNone(bq.control_verdict(log + stray + '\n', CASES, both))
        # Another check fails, or the per-kernel summary is missing.
        guard = state_line('guard', (F32, 0, 1, NAMES.index('ones')))
        self.assertIsNotNone(bq.control_verdict(log + guard + '\n', CASES, both))
        self.assertIsNotNone(bq.control_verdict(log.replace('24 of 90 cases', '23 of 90 cases'), CASES, both))
        self.assertIsNotNone(bq.control_verdict(log.replace('FAIL: arm_biquad_cascade_df1_f16 24 of 90 cases\n', ''),
                                                CASES, both))
        # A failure the image reports outside its cases.
        self.assertIsNotNone(bq.control_verdict(log + 'FAIL: case 3 names no kernel\n', CASES, both))
        self.assertIsNotNone(bq.control_verdict(
            log + 'FAIL: arm_biquad_cascade_df1_f32 set=0 stages=1 split=nosuch state: x\n', CASES, both))


if __name__ == '__main__':
    unittest.main()
