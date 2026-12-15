#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fvp_ci_plan.py: python3 -m unittest Testing/Regression/test_fvp_ci_plan.py"""
import contextlib
import fnmatch
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fvp_ci_plan as plan  # noqa: E402

# Untracked files count so that a new file passes before it is committed.
TRACKED = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=plan.REPO,
                         capture_output=True, text=True, check=True).stdout.splitlines()
EVERY = [r['name'] for r in plan.RUNNERS]
SOURCE = (plan.REPO / plan.PLAN).read_text()


def matrix(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        assert plan.main(argv) == 0
    return json.loads(out.getvalue())['include']


def run(argv):
    """The selected runners' names in RUNNERS order, whatever shards they are in."""
    names = [r['name'] for shard in matrix(argv) for r in json.loads(shard['runners'])]
    assert len(names) == len(set(names)), names
    return sorted(names, key=EVERY.index)


def run_changed(paths, base='HEAD'):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
        f.write('\n'.join(paths) + '\n')
    try:
        return run(['--changed', f.name, '--base', base])
    finally:
        Path(f.name).unlink()


def without_runner(source, name):
    """source with the RUNNERS entry named name removed."""
    entry = r"\n    \{'name': '" + name + r"'.*?(?=\n    (?:\{'name'|mve_tail_loads\(|# ))"
    edited = re.sub(entry, '', source, count=1, flags=re.S)
    assert edited != source, name
    return edited


class Plan(unittest.TestCase):
    def test_every_fvp_runner_is_planned(self):
        fvp = {p.name for p in plan.HERE.glob('run_*.py') if '--fvp-root' in p.read_text()}
        self.assertEqual(fvp, {r['script'] for r in plan.RUNNERS})

    def test_names_unique(self):
        names = [r['name'] for r in plan.RUNNERS]
        self.assertEqual(len(names), len(set(names)))

    def test_every_pattern_matches_a_tracked_file(self):
        for r in plan.RUNNERS:
            for p in r['paths'] + plan.SHARED:
                with self.subTest(runner=r['name'], pattern=p):
                    self.assertTrue(any(fnmatch.fnmatchcase(f, p) for f in TRACKED))
            for f in plan.own_files(r)[:1]:
                self.assertIn(f, TRACKED)

    def test_every_planned_file_can_start_the_workflow(self):
        # The workflow's own path filter decides whether the planner runs at all: a file a runner depends on
        # that the filter leaves out would never select it.
        text = (plan.REPO / '.github/workflows/fvp-regressions.yml').read_text()
        block = re.search(r"  pull_request:\n(?:    .*\n)*?    paths:\n((?:      - '.*'\n)+)", text).group(1)
        filters = [line.split("'")[1] for line in block.splitlines()]
        self.assertIn('Source/**', filters)
        for r in plan.RUNNERS:
            for pattern in r['paths'] + plan.own_files(r) + plan.SHARED:
                for f in (f for f in TRACKED if fnmatch.fnmatchcase(f, pattern)):
                    self.assertTrue(any(fnmatch.fnmatchcase(f, w) for w in filters), (r['name'], f))

    def test_merge_runs_use_the_pull_request_path_filter(self):
        # A merge into ambiq/integration runs every runner; it must start on the same files a pull request does.
        text = (plan.REPO / '.github/workflows/fvp-regressions.yml').read_text()
        blocks = {}
        for event in ('pull_request', 'push'):
            m = re.search(r"  %s:\n(?:    .*\n)*?    paths:\n((?:      - '.*'\n)+)" % event, text)
            self.assertIsNotNone(m, event)
            blocks[event] = m.group(1)
        self.assertEqual(blocks['push'], blocks['pull_request'])
        self.assertRegex(text, r"  push:\n    branches: \[ambiq/integration\]\n")

    def test_control_paths_exist_and_builds_are_valid(self):
        for r in plan.RUNNERS:
            self.assertTrue(set(r['opts']) <= {'O2', 'O3', 'default'} and r['opts'], r['name'])
            self.assertTrue(set(r['compilers']) <= {'gcc', 'clang'} and 'gcc' in r['compilers'], r['name'])
            for a in r['control'] or []:
                if a.startswith('@'):
                    self.assertTrue((plan.REPO / a[1:]).exists(), (r['name'], a))

    def test_sin_cos_q31_builds_and_control(self):
        entry = next(r for r in plan.RUNNERS if r['name'] == 'mve_sin_cos_q31')
        self.assertEqual(entry['opts'], ['O2', 'O3'])
        self.assertEqual(entry['compilers'], ['gcc', 'clang'])
        self.assertEqual(entry['control'], ['--source', '@Source/ControllerFunctions/arm_sin_cos_q31.c'])

    def test_kernel_change_selects_only_its_runners(self):
        for path in ('Source/ControllerFunctions/arm_sin_cos_q31.c',
                     'Testing/Regression/mve_sin_cos_q31.c', 'Testing/Regression/run_mve_sin_cos_q31.py'):
            self.assertEqual(run_changed([path]), ['mve_sin_cos_q31'])
        for kind in ('q31', 'q15'):
            self.assertEqual(run_changed([f'Source/ControllerFunctions/arm_pid_init_{kind}.c']),
                             ['pid_init_single_saturation'])
        for own in ('Testing/Regression/pid_init_single_saturation.c',
                    'Testing/Regression/run_pid_init_single_saturation.py'):
            self.assertEqual(run_changed([own]), ['pid_init_single_saturation'])
        for own in ('Testing/Regression/clarke_park_q31_saturation.c',
                    'Testing/Regression/run_clarke_park_q31_saturation.py'):
            self.assertEqual(run_changed([own]), ['clarke_park_q31_saturation'])
        entry = next(r for r in plan.RUNNERS if r['name'] == 'clarke_park_q31_saturation')
        self.assertEqual(entry['opts'], plan.O2_O3)
        self.assertEqual(entry['compilers'], plan.BOTH)
        self.assertEqual(entry['control'], ['--source', '@Include/dsp/controller_functions.h'])
        self.assertEqual(run_changed(['Source/ControllerFunctions/arm_pid_reset_q15.c']), ['dsp_pid_q15_exact'])
        self.assertEqual(run_changed(['Testing/Regression/dsp_pid_q15_exact.c']), ['dsp_pid_q15_exact'])
        self.assertEqual(run_changed(['Testing/Regression/run_dsp_pid_q15_exact.py']), ['dsp_pid_q15_exact'])
        for name in ('arm_iir_lattice_q15.c', 'arm_iir_lattice_q31.c', 'arm_iir_lattice_init_q15.c',
                     'arm_iir_lattice_init_q31.c'):
            self.assertEqual(run_changed(['Source/FilteringFunctions/' + name]), ['iir_lattice_state_copy'])
        self.assertEqual(run_changed(['Testing/Regression/iir_lattice_state_copy.c']), ['iir_lattice_state_copy'])
        self.assertEqual(run_changed(['Testing/Regression/run_iir_lattice_state_copy.py']),
                         ['iir_lattice_state_copy'])
        self.assertEqual(run_changed(['Testing/Regression/test_run_iir_lattice_state_copy.py']), [])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_iir_lattice_f32.c']), [])
        for name in ('arm_lms_q15.c', 'arm_lms_norm_q15.c', 'arm_lms_q31.c', 'arm_lms_norm_q31.c',
                     'arm_lms_init_q15.c', 'arm_lms_norm_init_q15.c', 'arm_lms_init_q31.c', 'arm_lms_norm_init_q31.c'):
            self.assertEqual(run_changed(['Source/FilteringFunctions/' + name]), ['lms_post_shift'])
        for own in ('Testing/Regression/lms_post_shift.c', 'Testing/Regression/run_lms_post_shift.py'):
            self.assertEqual(run_changed([own]), ['lms_post_shift'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_lms_f32.c']), [])
        entry = next(r for r in plan.RUNNERS if r['name'] == 'lms_post_shift')
        self.assertEqual(entry['control'], [a for k in ('arm_lms_q15.c', 'arm_lms_norm_q15.c', 'arm_lms_q31.c',
                                                         'arm_lms_norm_q31.c')
                                            for a in ('--source', '@Source/FilteringFunctions/' + k)])
        self.assertEqual(run_changed(['Source/StatisticsFunctions/arm_mse_q31.c']),
                         ['mve_mse_q31_exact', 'mve_tail_loads_fixed'])
        self.assertEqual(run_changed(['Source/ComplexMathFunctions/arm_cmplx_dot_prod_q31.c']),
                         ['mve_cmplx_q31_q15_exact'])
        self.assertEqual(run_changed(['Source/ComplexMathFunctions/arm_cmplx_mag_q31.c']),
                         ['mve_cmplx_mag_q31_exact'])
        self.assertEqual(run_changed(['Source/FastMathFunctions/arm_vlog_q31.c']), ['mve_fast_math_exact'])
        self.assertEqual(run_changed(['Source/FastMathFunctions/arm_atan2_f32.c']), ['mve_fast_math_exact'])
        self.assertEqual(run_changed(['Source/FastMathFunctions/arm_vlog_f16.c']), ['mve_fast_math_f16_exact'])
        self.assertEqual(run_changed(['Source/FastMathFunctions/arm_vexp_f16.c']), ['mve_fast_math_f16_exact'])
        self.assertEqual(run_changed(['Testing/Regression/mve_fast_math_f16_exact.c']), ['mve_fast_math_f16_exact'])
        for changed in ('Source/FastMathFunctions/arm_atan2_f16.c', 'Testing/Regression/fast_math_atan2_f16_zero.c',
                        'Testing/Regression/run_fast_math_atan2_f16_zero.py'):
            self.assertEqual(run_changed([changed]), ['fast_math_atan2_f16_zero'])
        self.assertEqual(run_changed(['Source/SVMFunctions/arm_svm_sigmoid_predict_f16.c']),
                         ['mve_fast_math_f16_exact', 'mve_svm_predict_exact'])
        for kernel in ('linear', 'polynomial', 'rbf', 'sigmoid'):
            for kind in ('f32', 'f16'):
                for step in ('init', 'predict'):
                    if (kernel, kind, step) != ('sigmoid', 'f16', 'predict'):
                        self.assertEqual(run_changed([f'Source/SVMFunctions/arm_svm_{kernel}_{step}_{kind}.c']),
                                         ['mve_svm_predict_exact'])
        for own in ('Testing/Regression/mve_svm_predict_exact.c', 'Testing/Regression/run_mve_svm_predict_exact.py'):
            self.assertEqual(run_changed([own]), ['mve_svm_predict_exact'])
        self.assertEqual(run_changed(['Source/SVMFunctions/SVMFunctions.c']), [])
        for changed in ('Source/BayesFunctions/arm_gaussian_naive_bayes_predict_f32.c',
                        'Source/BayesFunctions/arm_gaussian_naive_bayes_predict_f16.c',
                        'Testing/Regression/mve_bayes_tail.c', 'Testing/Regression/run_mve_bayes_tail.py'):
            self.assertEqual(run_changed([changed]), ['mve_bayes_tail'])
        for kind, group in (('q7', 'fixed'), ('q15', 'fixed'), ('q31', 'fixed'), ('f32', 'f32'), ('f16', 'f16')):
            self.assertEqual(run_changed([f'Source/BasicMathFunctions/arm_clip_{kind}.c']),
                             ['mve_clip_tail_loads', f'mve_tail_loads_{group}'])
        for own in ('Testing/Regression/mve_clip_tail_loads.c', 'Testing/Regression/run_mve_clip_tail_loads.py'):
            self.assertEqual(run_changed([own]), ['mve_clip_tail_loads'])
        self.assertEqual(run_changed(['Testing/Regression/test_run_mve_clip_tail_loads.py']), [])
        for kind in ('f16', 'f32'):
            self.assertEqual(run_changed([f'Source/StatisticsFunctions/arm_kullback_leibler_{kind}.c']),
                             ['mve_kullback_leibler_special', f'mve_tail_loads_{kind}'])
            self.assertEqual(run_changed([f'Source/StatisticsFunctions/arm_entropy_{kind}.c']),
                             [f'mve_tail_loads_{kind}'])
        self.assertEqual(run_changed(['Source/StatisticsFunctions/arm_kullback_leibler_f64.c']), [])
        for own in ('Testing/Regression/mve_kullback_leibler_special.c',
                    'Testing/Regression/run_mve_kullback_leibler_special.py'):
            self.assertEqual(run_changed([own]), ['mve_kullback_leibler_special'])
        self.assertEqual(run_changed(['Testing/Regression/run_mve_matvec_tail.py']), ['mve_matvec_tail'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_fir_interpolate_q31.c']), ['mve_q31_filter_exact'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_fir_decimate_q31.c']),
                         ['mve_q31_filter_exact', 'mve_fir_decimate_fixed_state'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_fir_q31.c']),
                         ['mve_q31_filter_exact', 'mve_fir_q31_state_bound', 'filter_zero_length'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_biquad_cascade_df1_q31.c']),
                         ['mve_q31_filter_exact', 'filter_zero_length'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_fir_init_q31.c']),
                         ['mve_q31_filter_exact', 'mve_fir_q31_state_bound', 'filter_zero_length'])
        # The state-bound runner takes its integer model from the exactness runner.
        self.assertEqual(run_changed(['Testing/Regression/run_mve_q31_filter_exact.py']),
                         ['mve_q31_filter_exact', 'mve_fir_q31_state_bound'])
        self.assertEqual(run_changed(['Testing/Regression/mve_fir_q31_state_bound.c']), ['mve_fir_q31_state_bound'])
        self.assertEqual(run_changed(['Testing/Regression/mve_q31_filter_exact.c']), ['mve_q31_filter_exact'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_biquad_cascade_df1_init_q31.c']),
                         ['mve_q31_filter_exact', 'filter_zero_length'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_biquad_cascade_df1_q15.c']),
                         ['mve_biquad_q15_exact', 'filter_zero_length'])
        self.assertEqual(run_changed(['Source/FilteringFunctions/arm_biquad_cascade_df1_init_q15.c']),
                         ['mve_biquad_q15_exact', 'filter_zero_length'])
        self.assertEqual(run_changed(['Testing/Regression/mve_biquad_q15_exact.c']), ['mve_biquad_q15_exact'])
        for kernel in ('InterpolationFunctions/arm_spline_interp_f32.c',
                       'InterpolationFunctions/arm_spline_interp_init_f32.c', 'SupportFunctions/arm_sort_f32.c',
                       'SupportFunctions/arm_sort_init_f32.c', 'SupportFunctions/arm_bitonic_sort_f32.c',
                       'SupportFunctions/arm_bubble_sort_f32.c', 'SupportFunctions/arm_heap_sort_f32.c',
                       'SupportFunctions/arm_insertion_sort_f32.c', 'SupportFunctions/arm_quick_sort_f32.c',
                       'SupportFunctions/arm_selection_sort_f32.c', 'SupportFunctions/arm_merge_sort_f32.c',
                       'SupportFunctions/arm_merge_sort_init_f32.c'):
            self.assertEqual(run_changed(['Source/' + kernel]), ['spline_sort_bounds'], kernel)
        self.assertEqual(run_changed(['Testing/Regression/spline_sort_bounds.c']), ['spline_sort_bounds'])
        self.assertEqual(run_changed(['Testing/Regression/mve_tail_loads_f16.c']), ['mve_tail_loads_f16'])
        for t in ('f32', 'f16'):
            for i in ('', '_init'):
                self.assertEqual(run_changed([f'Source/FilteringFunctions/arm_biquad_cascade_df1{i}_{t}.c']),
                                 ['mve_biquad_df1_float_state']
                                 + (['mve_biquad_df1_f16_init_coeffs'] if (i, t) == ('_init', 'f16') else [])
                                 + (['mve_helium_order_reference'] if t == 'f32' else []) + ['filter_zero_length'])
        self.assertEqual(run_changed(['Testing/Regression/mve_biquad_df1_float_state.c']),
                         ['mve_biquad_df1_float_state'])
        for changed in ('Testing/Regression/mve_biquad_df1_f16_init_coeffs.c',
                        'Testing/Regression/run_mve_biquad_df1_f16_init_coeffs.py',
                        'Testing/Patterns/DSP/Filtering/BIQUAD/BIQUADF16/BiquadCoefs1_f16.txt',
                        'Testing/Patterns/DSP/Filtering/BIQUAD/BIQUADF16/AllBiquadCoefs2_f16.txt'):
            self.assertEqual(run_changed([changed]), ['mve_biquad_df1_f16_init_coeffs'])
        self.assertEqual(run_changed(['Testing/Patterns/DSP/Filtering/BIQUAD/BIQUADF16/BiquadInput1_f16.txt']), [])
        for changed in ('Source/FilteringFunctions/arm_fir_q15.c', 'Source/FilteringFunctions/arm_fir_q7.c',
                        'Source/FilteringFunctions/arm_fir_init_q15.c', 'Source/FilteringFunctions/arm_fir_init_q7.c',
                        'Testing/Regression/mve_fir_q15_q7_exact.c'):
            self.assertEqual(run_changed([changed]), ['mve_fir_q15_q7_exact']
                             + (['filter_zero_length'] if changed.endswith(('_q7.c', 'init_q15.c')) else []))
        for kernel in ('arm_float_to_q7.c', 'arm_float_to_q15.c', 'arm_float_to_q31.c', 'arm_f16_to_q15.c'):
            self.assertEqual(run_changed(['Source/SupportFunctions/' + kernel]), ['mve_float_to_q_exact'])
        self.assertEqual(run_changed(['Testing/Regression/mve_float_to_q_exact.c']), ['mve_float_to_q_exact'])
        for kernel in ('arm_mfcc_f32.c', 'arm_mfcc_f16.c', 'arm_mfcc_q31.c', 'arm_mfcc_init_q15.c',
                       'arm_rfft_fast_f32.c'):
            self.assertEqual(run_changed(['Source/TransformFunctions/' + kernel]), ['mve_mfcc_tmp_buffer'])
        self.assertEqual(run_changed(['Source/TransformFunctions/arm_transform_buffer_sizes.c']),
                         ['mve_mfcc_tmp_buffer', 'mve_rfft_input_bound'])
        self.assertEqual(run_changed(['Source/ComplexMathFunctions/arm_cmplx_mag_f32.c']),
                         ['cmplx_mag_f32_exact', 'mve_mfcc_tmp_buffer'])
        self.assertEqual(run_changed(['Source/ComplexMathFunctions/arm_cmplx_mag_f16.c']),
                         ['mve_cmplx_mag_f16_small', 'mve_mfcc_tmp_buffer', 'mve_tail_loads_remainder'])
        self.assertEqual(run_changed(['Testing/Regression/mve_cmplx_mag_f16_small.c']), ['mve_cmplx_mag_f16_small'])
        self.assertEqual(run_changed(['Testing/Source/Tests/mfccdata_f16.c']), ['mve_mfcc_tmp_buffer'])
        self.assertEqual(run_changed(['Source/ComplexMathFunctions/arm_cmplx_mult_cmplx_f32.c']),
                         ['mve_helium_order_reference'])
        self.assertEqual(run_changed(['Source/MatrixFunctions/arm_mat_cmplx_mult_f32.c']),
                         ['mve_helium_order_reference', 'mve_mat_cmplx_mult_tail', 'mve_tail_loads_f32'])
        self.assertEqual(run_changed(['Source/MatrixFunctions/arm_mat_vec_mult_f32.c']),
                         ['mve_helium_order_reference', 'mve_matvec_tail', 'mve_tail_loads_f32'])
        for kernel in ('arm_cmplx_mult_cmplx_f32.c', 'arm_mat_cmplx_mult_f32.c', 'arm_mat_vec_mult_f32.c',
                       'arm_biquad_cascade_df1_f32.c'):
            self.assertEqual(run_changed(['Testing/hct/host_reference/helium_order/' + kernel]),
                             ['mve_helium_order_reference'])
        self.assertEqual(run_changed(['Testing/Regression/mve_helium_order_reference.c']),
                         ['mve_helium_order_reference'])
        for kind, before, after in (('f32', ['mve_helium_order_reference'], ['mve_tail_loads_f32']),
                                    ('f16', [], ['mve_tail_loads_f16']),
                                    ('q31', ['mve_mat_q31_products'], ['mve_tail_loads_fixed']),
                                    ('q15', ['mat_q15_scale_cmplx_exact'], ['mve_tail_loads_fixed'])):
            self.assertEqual(run_changed([f'Source/MatrixFunctions/arm_mat_cmplx_mult_{kind}.c']),
                             before + ['mve_mat_cmplx_mult_tail'] + after)
        self.assertEqual(run_changed(['Testing/Regression/mve_mat_cmplx_mult_tail.c']), ['mve_mat_cmplx_mult_tail'])
        for kernel, before in (('mult_q31', ['mve_mat_q31_products']), ('mult_opt_q31', ['mve_mat_q31_products']),
                               ('mult_q15', []), ('mult_q7', []), ('trans_q31', ['mve_mat_q31_products']),
                               ('trans_q15', []), ('trans_q7', []), ('cmplx_trans_q31', []),
                               ('cmplx_trans_q15', [])):
            self.assertEqual(run_changed([f'Source/MatrixFunctions/arm_mat_{kernel}.c']),
                             before + ['mve_mat_mult_tail', 'mve_tail_loads_fixed'], kernel)
        for kind in ('f32', 'f16'):
            self.assertEqual(run_changed([f'Source/MatrixFunctions/arm_mat_cmplx_trans_{kind}.c']),
                             ['mve_mat_mult_tail', f'mve_tail_loads_{kind}'])
        self.assertEqual(run_changed(['Testing/Regression/mve_mat_mult_tail.c']), ['mve_mat_mult_tail'])
        self.assertEqual(run_changed(['Testing/Regression/run_mve_mat_mult_tail.py']), ['mve_mat_mult_tail'])
        # The fixed-point MFCC hands its pSrc, which ends at a guard, to arm_rfft_q31 and arm_rfft_q15.
        for kind in ('q31', 'q15'):
            self.assertEqual(run_changed([f'Source/TransformFunctions/arm_rfft_{kind}.c']),
                             ['mve_fixed_fft_reference', 'mve_mfcc_tmp_buffer', 'mve_rfft_input_bound',
                              'mve_rfft_table_guards'])
            self.assertEqual(run_changed([f'Source/TransformFunctions/arm_rfft_init_{kind}.c']),
                             ['mve_fixed_fft_reference', 'mve_rfft_input_bound'])
            for n in (32, 8192):
                self.assertEqual(run_changed([f'Source/TransformFunctions/RFFTFixedTables/arm_rfft_init_{n}_{kind}.c']),
                                 ['mve_rfft_input_bound'])
        self.assertEqual(run_changed(['Source/CommonTables/arm_common_tables.c']),
                         ['mve_sin_cos_q31', 'cmplx_mag_mult_real_exact', 'mve_cmplx_mag_q31_exact', 'mve_fast_math_exact',
                          'mve_kullback_leibler_special', 'mve_cfft_q31_guard', 'mve_cfft_q15_unaligned',
                          'mve_cfft_overread', 'mve_fixed_fft_reference', 'mve_rfft_input_bound',
                          'mve_svm_predict_exact', 'mve_rfft_table_guards'])
        self.assertEqual(run_changed(['Source/CommonTables/arm_common_tables_f16.c']),
                         ['mve_fast_math_f16_exact', 'mve_kullback_leibler_special', 'mve_cfft_overread',
                          'mve_svm_predict_exact'])
        for own in ('Scripts/genFixedRFFTTwiddleCoefs.py', 'Testing/Regression/mve_rfft_input_bound.c',
                    'Testing/Regression/run_mve_rfft_input_bound.py'):
            self.assertEqual(run_changed([own]), ['mve_rfft_input_bound'])
        self.assertEqual(run_changed(['Source/TransformFunctions/arm_cfft_q15.c']),
                         ['mve_cfft_q15_unaligned', 'mve_cfft_overread', 'mve_fixed_fft_reference'])
        for own in ('arm_cfft_q15.c', 'arm_rfft_q31.c', 'fixed_fft.h'):
            self.assertEqual(run_changed(['Testing/hct/host_reference/helium_order/' + own]),
                             ['mve_fixed_fft_reference'])
        for own in ('Testing/Regression/mve_cfft_q15_unaligned.c',
                    'Testing/Regression/run_mve_cfft_q15_unaligned.py'):
            self.assertEqual(run_changed([own]), ['mve_cfft_q15_unaligned'])

        for own in plan.ZERO_LENGTH_FILES:
            self.assertIn('filter_zero_length', run_changed(['Source/FilteringFunctions/' + own]), own)
        for own in ('Testing/Regression/filter_zero_length.c', 'Testing/Regression/run_filter_zero_length.py'):
            self.assertEqual(run_changed([own]), ['filter_zero_length'])
        for other in ('arm_fir_q15.c', 'arm_fir_decimate_f32.c', 'arm_lms_f32.c', 'arm_fir_sparse_f32.c'):
            self.assertNotIn('filter_zero_length', run_changed(['Source/FilteringFunctions/' + other]), other)

    def test_unrelated_change_selects_nothing(self):
        self.assertEqual(run_changed(['README.md', 'Source/DistanceFunctions/DistanceFunctions.c']), [])
        self.assertEqual(run_changed([]), [])

    def test_shared_change_selects_everything(self):
        self.assertEqual(run_changed(['Include/arm_math.h']), EVERY)
        self.assertEqual(run_changed(['.github/workflows/fvp-regressions.yml']), EVERY)
        self.assertEqual(run_changed(['Testing/Regression/fvp_ci_run.py']), EVERY)
        self.assertEqual(run_changed(['Testing/cmake/vcpkg-configuration.json']), EVERY)
        self.assertEqual(run(['--all']), EVERY)

    def test_planner_tests_select_nothing(self):
        self.assertEqual(run_changed(['Testing/Regression/test_fvp_ci_plan.py',
                                      'Testing/Regression/test_fvp_ci_run.py']), [])

    def test_plan_is_not_shared(self):
        self.assertNotIn(plan.PLAN, plan.SHARED)
        self.assertIn('.github/workflows/fvp-regressions.yml', plan.SHARED)


class Arguments(unittest.TestCase):
    def rejected(self, argv):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            plan.main(argv)
        self.assertEqual(raised.exception.code, 2)

    def test_scope_is_required(self):
        self.rejected([])
        self.rejected(['--base', 'HEAD'])

    def test_changed_needs_base(self):
        with tempfile.NamedTemporaryFile('w', suffix='.txt') as f:
            self.rejected(['--changed', f.name])
            self.rejected(['--changed', f.name, '--base', ''])

    def test_all_takes_no_base(self):
        self.rejected(['--all', '--base', 'HEAD'])

    def test_shards_must_be_a_positive_integer(self):
        for bad in ('0', '-1', 'x', '1.5', ''):
            with self.subTest(shards=bad):
                self.rejected(['--all', '--shards', bad])
        self.assertEqual(len(matrix(['--all', '--shards', '1'])), 1)


class Shards(unittest.TestCase):
    def test_default_is_four_balanced_shards(self):
        shards = matrix(['--all'])
        self.assertEqual([s['name'] for s in shards], [f'shard {i} of 4' for i in range(1, 5)])
        sizes = [len(json.loads(s['runners'])) for s in shards]
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        self.assertEqual(sum(sizes), len(plan.RUNNERS))

    def test_round_robin_over_sorted_names(self):
        ordered = sorted(EVERY)
        for count in (1, 2, 3, 4, 7):
            shards = matrix(['--all', '--shards', str(count)])
            for i, shard in enumerate(shards):
                self.assertEqual([r['name'] for r in json.loads(shard['runners'])], ordered[i::count])

    def test_deterministic_and_independent_of_order(self):
        self.assertEqual(matrix(['--all']), matrix(['--all']))
        self.assertEqual(plan.shards(list(reversed(plan.RUNNERS)), 4), plan.shards(plan.RUNNERS, 4))

    def test_capped_by_the_selection(self):
        shards = matrix(['--all', '--shards', str(len(plan.RUNNERS) + 10)])
        self.assertEqual(len(shards), len(plan.RUNNERS))
        self.assertTrue(all(len(json.loads(s['runners'])) == 1 for s in shards))
        self.assertEqual([s['name'] for s in matrix(['--all', '--shards', '1'])], ['shard 1 of 1'])
        two = [r for r in plan.RUNNERS if r['name'] in ('mve_sin_cos_q31', 'mve_bayes_tail')]
        self.assertEqual(len(plan.shards(two, 4)), 2)

    def test_empty_selection_emits_no_jobs(self):
        self.assertEqual(plan.shards([], 4), [])
        with tempfile.NamedTemporaryFile('w', suffix='.txt') as f:
            f.write('README.md\n')
            f.flush()
            self.assertEqual(matrix(['--changed', f.name, '--base', 'HEAD']), [])

    def test_entries_carry_what_the_driver_needs(self):
        by_name = {r['name']: r for r in plan.RUNNERS}
        for shard in matrix(['--all', '--shards', '3']):
            runners = json.loads(shard['runners'])
            self.assertEqual(set(shard), {'name', 'clang', 'upstream', 'runners'})
            self.assertEqual(shard['clang'], any('clang' in r['compilers'] for r in runners))
            self.assertEqual(shard['upstream'], any(r['control'] for r in runners))
            for r in runners:
                self.assertEqual(set(r), {'name', 'script', 'args', 'opts', 'compilers', 'control'})
                self.assertEqual(r, {k: by_name[r['name']][k] for k in r})

    def test_flags_follow_the_shard(self):
        gcc_only = [r for r in plan.RUNNERS if r['compilers'] == plan.GCC]
        self.assertTrue(gcc_only)
        self.assertEqual({s['clang'] for s in plan.shards(gcc_only, 4)}, {False})
        guard = [r for r in plan.RUNNERS if r['name'] == 'mve_cfft_q31_guard']
        self.assertEqual(guard[0]['control'], None)
        self.assertEqual([(s['clang'], s['upstream']) for s in plan.shards(guard, 4)], [(True, False)])


class PlanChange(unittest.TestCase):
    """A change to fvp_ci_plan.py, against a base whose source the tests supply."""

    def against(self, base_source, extra=()):
        with mock.patch.object(plan, 'git_show', return_value=base_source):
            return run_changed([plan.PLAN, *extra], base='base')

    def test_identical_base_selects_nothing(self):
        self.assertEqual(self.against(SOURCE), [])

    def test_added_runner_selects_only_it(self):
        self.assertEqual(self.against(without_runner(SOURCE, 'mve_bayes_tail')), ['mve_bayes_tail'])

    def test_added_runner_and_its_new_constants(self):
        base = without_runner(SOURCE, 'mve_bayes_tail')
        base = re.sub(r"\nBAYES_KERNELS = .*\n", '\n', base, count=1)
        self.assertNotIn('BAYES_KERNELS =', base)
        self.assertEqual(self.against(base), ['mve_bayes_tail'])

    def test_added_runners_and_a_kernel_change(self):
        base = without_runner(without_runner(SOURCE, 'mve_bayes_tail'), 'mve_sin_cos_q31')
        self.assertEqual(self.against(base, ['Source/StatisticsFunctions/arm_mse_q31.c']),
                         ['mve_sin_cos_q31', 'mve_mse_q31_exact', 'mve_bayes_tail', 'mve_tail_loads_fixed'])

    def test_changed_entry_selects_only_it(self):
        old = "'opts': O2_O3, 'compilers': BOTH, 'paths': [ST + 'arm_mse_q31.c'],"
        self.assertEqual(SOURCE.count(old), 1)
        base = SOURCE.replace(old, "'opts': ['O3'], 'compilers': BOTH, 'paths': [ST + 'arm_mse_q31.c'],")
        self.assertEqual(self.against(base), ['mve_mse_q31_exact'])

    def test_removed_runner_selects_nothing(self):
        extra = "    {'name': 'gone', 'script': 'run_gone.py', 'args': [], 'opts': O2_O3, 'compilers': BOTH,\n" \
                "     'paths': [], 'control': None},\n"
        base = SOURCE.replace('RUNNERS = [\n', 'RUNNERS = [\n' + extra, 1)
        self.assertEqual(self.against(base), [])

    def test_shared_change_selects_everything(self):
        base = SOURCE.replace("'Testing/Regression/fvp_ci_run.py', ", '', 1)
        self.assertNotEqual(base, SOURCE)
        self.assertEqual(self.against(base), EVERY)

    def test_selection_code_change_selects_everything(self):
        old = '    return any(fnmatch.fnmatchcase(f, p) for f in changed for p in patterns)\n'
        self.assertEqual(SOURCE.count(old), 1)
        self.assertEqual(self.against(SOURCE.replace(old, old.replace('any(', 'all('))), EVERY)
        self.assertEqual(self.against(SOURCE + '\nselected = own_files\n'), EVERY)
        self.assertEqual(self.against(SOURCE.replace('import json\n', '')), EVERY)

    def test_value_the_selection_reads_selects_everything(self):
        self.assertEqual(self.against(SOURCE.replace("PLAN = 'Testing/Regression/fvp_ci_plan.py'",
                                                     "PLAN = 'Testing/Regression/other.py'", 1)), EVERY)

    def test_unloadable_base_selects_everything(self):
        for base in ('this is not python', SOURCE + '\nraise RuntimeError("no")\n', SOURCE + '\nRUNNERS = 3\n',
                     SOURCE + '\nRUNNERS = RUNNERS + RUNNERS[:1]\n', SOURCE + '\nRUNNERS[0][0] = 1\n', ''):
            with self.subTest(base=base[-40:]):
                self.assertEqual(self.against(base), EVERY)

    def test_missing_base_revision_selects_everything(self):
        error = subprocess.CalledProcessError(128, ['git', 'show'])
        with mock.patch.object(plan, 'git_show', side_effect=error):
            self.assertEqual(run_changed([plan.PLAN], base='base'), EVERY)
        self.assertEqual(run_changed([plan.PLAN], base='no-such-revision-' + '0' * 40), EVERY)

    def test_base_is_not_loaded_without_a_plan_change(self):
        with mock.patch.object(plan, 'git_show', side_effect=AssertionError('read the base')):
            self.assertEqual(run_changed(['Source/StatisticsFunctions/arm_mse_q31.c'], base='base'),
                             ['mve_mse_q31_exact', 'mve_tail_loads_fixed'])

    def test_base_does_not_touch_the_tree(self):
        before = subprocess.run(['git', 'status', '--porcelain'], cwd=plan.REPO, capture_output=True, text=True,
                                check=True).stdout
        self.against(without_runner(SOURCE, 'mve_bayes_tail'))
        self.assertIs(sys.modules['fvp_ci_plan'], plan)
        self.assertEqual(len(plan.RUNNERS), len(EVERY))
        after = subprocess.run(['git', 'status', '--porcelain'], cwd=plan.REPO, capture_output=True, text=True,
                               check=True).stdout
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
