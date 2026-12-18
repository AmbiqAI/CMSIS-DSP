#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Choose the Corstone-300 FVP regressions a change needs, for .github/workflows/fvp-regressions.yml.

Each entry names a runner, the files whose change selects it, the builds it runs and its negative control.
A control argument starting with '@' is a path in a checkout of the upstream base, which fvp_ci_run.py
substitutes. A change to this file selects the runners whose entry is new or differs from the one at --base,
and every runner when anything else that decides selection differs or the base cannot be read. Prints the
GitHub Actions matrix as JSON: {"include": [...]}, at most --shards jobs, empty when nothing is selected.
"""
import argparse
import ast
import fnmatch
import json
from pathlib import Path
import subprocess
import sys
import types

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SHARED = ['Include/**', 'PrivateInclude/**', 'Testing/Regression/corstone300_console.c',
          'Testing/Regression/regression_checks.h', 'Testing/cmake/target/corstone300_tests.ld',
          'Testing/cmake/target/tests_sections.ld', 'Testing/cmake/vcpkg-configuration.json',
          'Testing/Regression/fvp_ci_run.py', '.github/workflows/fvp-regressions.yml']
GCC = ['gcc']
BOTH = ['gcc', 'clang']
O2_O3 = ['O2', 'O3']
FIXED = ['default']  # the runner has no --opt and builds at -O3

S = 'Source/'
BM, CT, CM = S + 'BasicMathFunctions/', S + 'CommonTables/', S + 'ComplexMathFunctions/'
FI, MA, ST = S + 'FilteringFunctions/', S + 'MatrixFunctions/', S + 'StatisticsFunctions/'
SU, TR, FM = S + 'SupportFunctions/', S + 'TransformFunctions/', S + 'FastMathFunctions/'
IN = S + 'InterpolationFunctions/'
MIN_MAX = ['min', 'max', 'absmin', 'absmax']
CFFT_TYPES = ['f32', 'q31', 'q15', 'f16']
CMPLX_MAG_EXACT = ['mult_real_q31', 'mag_squared_q15', 'mag_squared_q31', 'mag_fast_q15']
CMPLX_EXACT = ['arm_cmplx_mult_cmplx_q15.c', 'arm_cmplx_mult_cmplx_q31.c', 'arm_cmplx_dot_prod_q31.c']
FAST_MATH = ['arm_vlog_q15.c', 'arm_vlog_q31.c', 'arm_vlog_f32.c', 'arm_vexp_f32.c', 'arm_atan2_f32.c']
FLOAT_TO_Q = ['arm_float_to_q7.c', 'arm_float_to_q15.c', 'arm_float_to_q31.c', 'arm_f16_to_q15.c']
SPLINE_SORT = [IN + 'arm_spline_interp_f32.c'] + [SU + f'arm_{k}_sort_f32.c' for k in ('bubble', 'selection',
                                                                                     'bitonic')]
FAST_MATH_F16 = ['arm_vlog_f16.c', 'arm_vexp_f16.c']
KULLBACK_LEIBLER_TYPES = ['f16', 'f32']
# The kernels the helium-order host reference stands for (Testing/hct/host_reference/CMakeLists.txt): float, then
# fixed-point FFTs.
HELIUM_ORDER = [CM + 'arm_cmplx_mult_cmplx_f32.c', MA + 'arm_mat_cmplx_mult_f32.c', MA + 'arm_mat_vec_mult_f32.c',
                FI + 'arm_biquad_cascade_df1_f32.c']
HELIUM_FFT = [f'arm_{k}_{t}.c' for t in ('q15', 'q31') for k in ('cfft', 'rfft')]
CMPLX_MULT_TYPES = ['f32', 'f16', 'q31', 'q15']
MULT_TYPES = ['q31', 'opt_q31', 'q15', 'q7']
RFFT_TYPES = ['q31', 'q15']
SVM = S + 'SVMFunctions/'
HO = 'Testing/hct/host_reference/helium_order/'
SVM_KERNELS = [f'arm_svm_{k}_predict_{t}.c' for t in ('f32', 'f16') for k in ('polynomial', 'rbf', 'sigmoid')]
BAYES = S + 'BayesFunctions/'
BAYES_KERNELS = [f'arm_gaussian_naive_bayes_predict_{t}.c' for t in ('f32', 'f16')]
ZERO_LENGTH_BIQUADS = (('df1', ('f32', 'f16', 'q31', 'q15')), ('df2T', ('f64', 'f32', 'f16')),
                       ('stereo_df2T', ('f32', 'f16')))
ZERO_LENGTH_FILES = sorted(
    [f'arm_biquad_cascade_{k}{i}_{t}.c' for k, ts in ZERO_LENGTH_BIQUADS for t in ts for i in ('', '_init')]
    + [f'arm_biquad_cascade_df1_fast_{t}.c' for t in ('q31', 'q15')]
    + [f'arm_biquad_cascade_df1_32x64{i}_q31.c' for i in ('', '_init')]
    + [f'arm_fir{i}_{t}.c' for t in ('f64', 'f32', 'f16', 'q31', 'q7') for i in ('', '_init')]
    + ['arm_fir_fast_q31.c', 'arm_fir_init_q15.c']
    + [f'arm_fir_decimate_init_{t}.c' for t in ('f64', 'f32', 'q31', 'q15')]
    + [f'arm_fir_interpolate_init_{t}.c' for t in ('f32', 'q31', 'q15')])
BIQUADF16 = 'Testing/Patterns/DSP/Filtering/BIQUAD/BIQUADF16/'
BIQUADF16_COEFS = ['BiquadCoefs1_f16.txt', 'AllBiquadCoefs2_f16.txt']
CLIP = [f'arm_clip_{t}.c' for t in ('q7', 'q15', 'q31', 'f32', 'f16')]


def mve_tail_loads(group, sources, control):
    return {'name': f'mve_tail_loads_{group}', 'script': 'run_mve_tail_loads.py', 'args': ['--group', group],
            'opts': O2_O3, 'compilers': BOTH, 'paths': sources + [f'Testing/Regression/mve_tail_loads_{group}.c'],
            'control': ['--source', '@' + control]}


RUNNERS = [
    {'name': 'mve_sin_cos_q31', 'script': 'run_mve_sin_cos_q31.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [S + 'ControllerFunctions/arm_sin_cos_q31.c', CT + 'arm_common_tables.c'],
     'control': ['--source', '@' + S + 'ControllerFunctions/arm_sin_cos_q31.c']},
    {'name': 'pid_init_single_saturation', 'script': 'run_pid_init_single_saturation.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [S + f'ControllerFunctions/arm_pid_init_{t}.c' for t in ('q31', 'q15')],
     'control': ['--source', '@' + S + 'ControllerFunctions/arm_pid_init_q31.c']},
    {'name': 'clarke_park_q31_saturation', 'script': 'run_clarke_park_q31_saturation.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': ['Include/dsp/controller_functions.h'],
     'control': ['--source', '@Include/dsp/controller_functions.h']},
    {'name': 'dsp_pid_q15_exact', 'script': 'run_dsp_pid_q15_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [S + 'ControllerFunctions/arm_pid_reset_q15.c'],
     'control': ['--source', '@Include/dsp/controller_functions.h']},
    {'name': 'iir_lattice_state_copy', 'script': 'run_iir_lattice_state_copy.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [FI + f'arm_iir_lattice{i}_{t}.c' for t in ('q15', 'q31')
                                                 for i in ('', '_init')],
     'control': [a for t in ('q15', 'q31') for a in ('--source', '@' + FI + f'arm_iir_lattice_{t}.c')]},
    {'name': 'lms_post_shift', 'script': 'run_lms_post_shift.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [FI + f'arm_lms{n}{i}_{t}.c' for t in ('q15', 'q31')
                                                 for n in ('', '_norm') for i in ('', '_init')],
     'control': [a for t in ('q15', 'q31') for n in ('', '_norm')
                 for a in ('--source', '@' + FI + f'arm_lms{n}_{t}.c')]},
    {'name': 'mve_q31_product_truncation', 'script': 'run_mve_q31_product_truncation.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [BM + 'arm_dot_prod_q31.c', ST + 'arm_power_q31.c'],
     'control': ['--source', '@' + BM + 'arm_dot_prod_q31.c', '--source', '@' + ST + 'arm_power_q31.c']},
    {'name': 'mve_mat_q31_products', 'script': 'run_mve_mat_q31_products.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [MA + f for f in ('arm_mat_mult_q31.c', 'arm_mat_mult_opt_q31.c', 'arm_mat_cmplx_mult_q31.c',
                                'arm_mat_trans_q31.c')],
     'control': [a for f in ('arm_mat_mult_q31.c', 'arm_mat_mult_opt_q31.c', 'arm_mat_cmplx_mult_q31.c')
                 for a in ('--source', '@' + MA + f)]},
    {'name': 'mat_q15_scale_cmplx_exact', 'script': 'run_mat_q15_scale_cmplx_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [MA + f for f in ('arm_mat_scale_q15.c', 'arm_mat_cmplx_mult_q15.c', 'arm_mat_init_q15.c')],
     'control': ['--source', '@' + MA + 'arm_mat_scale_q15.c', '--source', '@' + MA + 'arm_mat_cmplx_mult_q15.c']},
    {'name': 'cmplx_mag_mult_real_exact', 'script': 'run_cmplx_mag_mult_real_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [CM + f'arm_cmplx_{k}.c' for k in CMPLX_MAG_EXACT] + [S + 'FastMathFunctions/arm_sqrt_q15.c',
                                                               CT + 'arm_common_tables.c'],
     'control': [a for k in CMPLX_MAG_EXACT for a in ('--source', '@' + CM + f'arm_cmplx_{k}.c')]},
    {'name': 'cmplx_mag_f32_exact', 'script': 'run_cmplx_mag_f32_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [CM + 'arm_cmplx_mag_f32.c', 'Testing/Regression/cmplx_mag_f32_reference.c'],
     'control': ['--control', 'no-nan-fixup', '--control', 'fused']},
    {'name': 'mve_min_max_ties', 'script': 'run_mve_min_max_ties.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [ST + f'arm_{op}_{t}.c' for t in ('q7', 'q15', 'q31') for op in MIN_MAX],
     'control': [a for t in ('q7', 'q15', 'q31') for op in MIN_MAX
                 for a in ('--source', '@' + ST + f'arm_{op}_{t}.c')]},
    {'name': 'mve_min_max_index', 'script': 'run_mve_min_max_index.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [ST + f'arm_{op}_{t}.c' for t in ('f32', 'q31', 'q15', 'q7', 'f16') for op in MIN_MAX],
     'control': ['--source', '@' + ST + 'arm_min_f32.c']},
    {'name': 'mve_mse_q31_exact', 'script': 'run_mve_mse_q31_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [ST + 'arm_mse_q31.c'],
     'control': ['--source', '@' + ST + 'arm_mse_q31.c']},
    {'name': 'mve_q31_filter_exact', 'script': 'run_mve_q31_filter_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FI + f'arm_{k}{i}_q31.c' for k in ('fir', 'fir_decimate', 'fir_interpolate', 'biquad_cascade_df1')
               for i in ('', '_init')],
     'control': [a for k in ('fir', 'fir_decimate', 'fir_interpolate', 'biquad_cascade_df1')
                 for a in ('--source', '@' + FI + f'arm_{k}_q31.c')]},
    {'name': 'mve_biquad_q15_exact', 'script': 'run_mve_biquad_q15_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FI + 'arm_biquad_cascade_df1_q15.c', FI + 'arm_biquad_cascade_df1_init_q15.c'],
     'control': ['--source', '@' + FI + 'arm_biquad_cascade_df1_q15.c']},
    {'name': 'mve_biquad_df1_float_state', 'script': 'run_mve_biquad_df1_float_state.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FI + f'arm_biquad_cascade_df1{i}_{t}.c' for t in ('f32', 'f16') for i in ('', '_init')],
     'control': [a for t in ('f32', 'f16') for a in ('--source', '@' + FI + f'arm_biquad_cascade_df1_{t}.c')]},
    # One class of its coefficient sets is the stages of Arm's BIQUADF16 patterns.
    {'name': 'mve_biquad_df1_f16_init_coeffs', 'script': 'run_mve_biquad_df1_f16_init_coeffs.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FI + 'arm_biquad_cascade_df1_init_f16.c'] + [BIQUADF16 + f for f in BIQUADF16_COEFS],
     'control': ['--source', '@' + FI + 'arm_biquad_cascade_df1_init_f16.c']},
    {'name': 'mve_fir_q15_q7_exact', 'script': 'run_mve_fir_q15_q7_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FI + f'arm_fir{i}_{t}.c' for t in ('q15', 'q7') for i in ('', '_init')],
     'control': [a for t in ('q15', 'q7') for a in ('--source', '@' + FI + f'arm_fir_{t}.c')]},
    {'name': 'mve_cmplx_q31_q15_exact', 'script': 'run_mve_cmplx_q31_q15_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [CM + f for f in CMPLX_EXACT],
     'control': [a for f in CMPLX_EXACT for a in ('--source', '@' + CM + f)]},
    {'name': 'mve_cmplx_mag_q31_exact', 'script': 'run_mve_cmplx_mag_q31_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [CM + 'arm_cmplx_mag_q31.c', FM + 'arm_sqrt_q31.c', CT + 'arm_common_tables.c'],
     'control': ['--source', '@' + CM + 'arm_cmplx_mag_q31.c']},
    {'name': 'mve_cmplx_mag_f16_small', 'script': 'run_mve_cmplx_mag_f16_small.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [CM + 'arm_cmplx_mag_f16.c'],
     'control': ['--source', '@' + CM + 'arm_cmplx_mag_f16.c']},
    {'name': 'mve_fast_math_exact', 'script': 'run_mve_fast_math_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FM + f for f in FAST_MATH] + ['Include/arm_vec_math.h', CT + 'arm_common_tables.c'],
     'control': [a for f in FAST_MATH for a in ('--source', '@' + FM + f)]
     + ['--vec-math-header', '@Include/arm_vec_math.h']},
    {'name': 'mve_float_to_q_exact', 'script': 'run_mve_float_to_q_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [SU + f for f in FLOAT_TO_Q],
     'control': [a for f in FLOAT_TO_Q for a in ('--source', '@' + SU + f)]},
    {'name': 'spline_sort_bounds', 'script': 'run_spline_sort_bounds.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [IN + 'arm_spline_interp_f32.c', IN + 'arm_spline_interp_init_f32.c', SU + 'arm_*sort*_f32.c'],
     'control': [a for f in SPLINE_SORT for a in ('--source', '@' + f)]},
    {'name': 'mve_fast_math_f16_exact', 'script': 'run_mve_fast_math_f16_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FM + f for f in FAST_MATH_F16] + ['Include/arm_vec_math_f16.h', CT + 'arm_common_tables_f16.c',
                                                 S + 'SVMFunctions/arm_svm_sigmoid_predict_f16.c'],
     'control': [a for f in FAST_MATH_F16 for a in ('--source', '@' + FM + f)]
     + ['--vec-math-header', '@Include/arm_vec_math_f16.h']},
    # The upstream kernel passes with ATfE, which keeps the signbit(y) test; the runner expects that.
    {'name': 'fast_math_atan2_f16_zero', 'script': 'run_fast_math_atan2_f16_zero.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [FM + 'arm_atan2_f16.c'],
     'control': ['--source', '@' + FM + 'arm_atan2_f16.c']},
    # The Helium loops take the logarithm of arm_vec_math.h and arm_vec_math_f16.h (Include/**, which selects
    # every runner) with the tables of CommonTables.
    {'name': 'mve_kullback_leibler_special', 'script': 'run_mve_kullback_leibler_special.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [ST + f'arm_kullback_leibler_{t}.c' for t in KULLBACK_LEIBLER_TYPES]
     + [CT + 'arm_common_tables.c', CT + 'arm_common_tables_f16.c'],
     'control': [a for t in KULLBACK_LEIBLER_TYPES for a in ('--source', '@' + ST + f'arm_kullback_leibler_{t}.c')]},
    # The upstream arm_cfft_q31.c passes this guard test with Arm GNU 14.3.1 (it fails only under 15.2.1).
    {'name': 'mve_cfft_q31_guard', 'script': 'run_mve_cfft_q31_guard.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [TR + f for f in ('arm_cfft_q31.c', 'arm_cfft_init_q31.c', 'arm_cfft_radix4_q31.c',
                                'arm_bitreversal2.c')]
     + [CT + f for f in ('arm_common_tables.c', 'arm_const_structs.c', 'arm_mve_tables.c')],
     'control': None},
    # arm_cfft_q15 documents no alignment requirement beyond the q15 element: a buffer at 2 mod 4 must work.
    {'name': 'mve_cfft_q15_unaligned', 'script': 'run_mve_cfft_q15_unaligned.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [TR + f for f in ('arm_cfft_q15.c', 'arm_cfft_init_q15.c', 'arm_cfft_radix4_q15.c',
                                'arm_bitreversal2.c')]
     + [CT + f for f in ('arm_common_tables.c', 'arm_const_structs.c', 'arm_mve_tables.c')],
     'control': ['--source', '@' + TR + 'arm_cfft_q15.c', '--vec-fft-header', '@PrivateInclude/arm_vec_fft.h']},
    {'name': 'mve_cfft_overread', 'script': 'run_mve_cfft_overread.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [TR + f'arm_cfft_{t}.c' for t in CFFT_TYPES] + [TR + f'arm_cfft_init_{t}.c' for t in CFFT_TYPES]
     + [TR + f for f in ('arm_cfft_radix4_f32.c', 'arm_cfft_radix4_q31.c', 'arm_cfft_radix4_q15.c',
                         'arm_cfft_radix8_f32.c', 'arm_cfft_radix8_f16.c', 'arm_bitreversal2.c')]
     + [CT + f for f in ('arm_common_tables.c', 'arm_const_structs.c', 'arm_mve_tables.c',
                         'arm_common_tables_f16.c', 'arm_const_structs_f16.c', 'arm_mve_tables_f16.c')]
     + [BM + 'arm_shift_q31.c', BM + 'arm_shift_q15.c'],
     'control': [a for t in CFFT_TYPES for a in ('--source', '@' + TR + f'arm_cfft_{t}.c')]},
    # The plain C sources helia-core-tester records the cortex-m55 goldens from, against the Helium kernels.
    {'name': 'mve_helium_order_reference', 'script': 'run_mve_helium_order_reference.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': HELIUM_ORDER + [HO + f.rsplit('/', 1)[1] for f in HELIUM_ORDER]
     + [FI + 'arm_biquad_cascade_df1_init_f32.c'],
     'control': ['--control', 'source-order']},
    {'name': 'mve_fixed_fft_reference', 'script': 'run_mve_fixed_fft_reference.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [TR + f for f in HELIUM_FFT] + [HO + f for f in HELIUM_FFT + ['fixed_fft.h']]
     + [TR + f'arm_{k}_init_{t}.c' for t in ('q15', 'q31') for k in ('cfft', 'rfft')]
     + [CT + f for f in ('arm_common_tables.c', 'arm_mve_tables.c')],
     'control': ['--control', 'planted']},
    {'name': 'mve_matvec_tail', 'script': 'run_mve_matvec_tail.py', 'args': [],
     'opts': FIXED, 'compilers': GCC, 'paths': [MA + 'arm_mat_vec_mult_f32.c'],
     'control': ['--matrix-source', '@' + MA + 'arm_mat_vec_mult_f32.c']},
    {'name': 'mve_matvec_tail_fixed', 'script': 'run_mve_matvec_tail_fixed.py', 'args': [],
     'opts': FIXED, 'compilers': GCC, 'paths': [MA + f'arm_mat_vec_mult_{t}.c' for t in ('q7', 'q15', 'q31')],
     'control': ['--datatype', 'q15', '--matrix-source', '@' + MA + 'arm_mat_vec_mult_q15.c']},
    {'name': 'mve_matvec_tail_f16', 'script': 'run_mve_matvec_tail_f16.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [MA + 'arm_mat_vec_mult_f16.c'],
     'control': ['--matrix-source', '@' + MA + 'arm_mat_vec_mult_f16.c']},
    {'name': 'mve_fir_f32_state_bound', 'script': 'run_mve_fir_f32_state_bound.py', 'args': [],
     'opts': FIXED, 'compilers': GCC, 'paths': [FI + 'arm_fir_f32.c', FI + 'arm_fir_init_f32.c'],
     'control': ['--fir-source', '@' + FI + 'arm_fir_f32.c']},
    # The expected outputs come from the integer model in run_mve_q31_filter_exact.py.
    {'name': 'mve_fir_q31_state_bound', 'script': 'run_mve_fir_q31_state_bound.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FI + 'arm_fir_q31.c', FI + 'arm_fir_init_q31.c', 'Testing/Regression/run_mve_q31_filter_exact.py'],
     'control': ['--source', '@' + FI + 'arm_fir_q31.c']},
    # The kernel's Nyquist block is sized for the vector lengths of arm_cmplx_mag_f32 and arm_cmplx_mag_f16. The
    # fixed-point kernels pass their pSrc, which ends at a guard, to arm_rfft_q31 and arm_rfft_q15.
    {'name': 'mve_mfcc_tmp_buffer', 'script': 'run_mve_mfcc_tmp_buffer.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [TR + f'arm_mfcc_{i}{t}.c' for t in ('f32', 'f16', 'q31', 'q15') for i in ('', 'init_')]
     + [TR + 'arm_rfft_q31.c', TR + 'arm_rfft_q15.c']
     + [TR + 'arm_rfft_fast_f32.c', TR + 'arm_rfft_fast_f16.c', CM + 'arm_cmplx_mag_f32.c',
        CM + 'arm_cmplx_mag_f16.c', TR + 'arm_transform_buffer_sizes.c', 'Testing/Source/Tests/mfccdata.c',
        'Testing/Source/Tests/mfccdata_f16.c', 'Testing/Include/Tests/mfccdata.h',
        'Testing/Include/Tests/mfccdata_f16.h'],
     'control': ['--source', '@' + TR + 'arm_mfcc_f32.c', '--source', '@' + TR + 'arm_mfcc_f16.c']},
    {'name': 'mve_mat_cmplx_mult_tail', 'script': 'run_mve_mat_cmplx_mult_tail.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [MA + f'arm_mat_cmplx_mult_{t}.c' for t in CMPLX_MULT_TYPES],
     'control': [a for t in CMPLX_MULT_TYPES for a in ('--source', '@' + MA + f'arm_mat_cmplx_mult_{t}.c')]},
    # arm_mat_mult_opt_q31, _q15 and _q7 transpose B; arm_helium_utils.h has the 32-bit and 16-bit transposes,
    # real and complex.
    {'name': 'mve_mat_mult_tail', 'script': 'run_mve_mat_mult_tail.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [MA + f'arm_mat_mult_{t}.c' for t in MULT_TYPES]
     + [MA + f'arm_mat_trans_{t}.c' for t in ('q31', 'q15', 'q7')]
     + [MA + f'arm_mat_cmplx_trans_{t}.c' for t in ('q31', 'q15', 'f32', 'f16')],
     'control': [a for t in MULT_TYPES for a in ('--source', '@' + MA + f'arm_mat_mult_{t}.c')]
     + ['--source', '@Include/arm_helium_utils.h']},
    # The split stages' expected outputs come from the master tables, which the generator of the compact tables
    # reads.
    {'name': 'mve_rfft_input_bound', 'script': 'run_mve_rfft_input_bound.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [TR + f'arm_rfft_{i}{t}.c' for t in RFFT_TYPES for i in ('', 'init_')]
     + [TR + 'RFFTFixedTables/*.c', TR + 'arm_transform_buffer_sizes.c', CT + 'arm_common_tables.c',
        'Scripts/genFixedRFFTTwiddleCoefs.py'],
     'control': [a for t in RFFT_TYPES for a in ('--source', '@' + TR + f'arm_rfft_{t}.c')]},
    # The linear kernels are the upstream ones: the control has nothing to replace them with.
    {'name': 'mve_svm_predict_exact', 'script': 'run_mve_svm_predict_exact.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [SVM + 'arm_svm_*_predict_f*.c', SVM + 'arm_svm_*_init_f*.c', CT + 'arm_common_tables.c',
               CT + 'arm_common_tables_f16.c'],
     'control': [a for f in SVM_KERNELS for a in ('--source', '@' + SVM + f)]},
    {'name': 'mve_bayes_tail', 'script': 'run_mve_bayes_tail.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [BAYES + f for f in BAYES_KERNELS],
     'control': [a for f in BAYES_KERNELS for a in ('--source', '@' + BAYES + f)]},
    {'name': 'mve_clip_tail_loads', 'script': 'run_mve_clip_tail_loads.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [BM + f for f in CLIP],
     'control': [a for f in CLIP for a in ('--source', '@' + BM + f)]},
    {'name': 'mve_fir_decimate_f32_state', 'script': 'run_mve_fir_decimate_f32_state.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [FI + 'arm_fir_decimate_f32.c', FI + 'arm_fir_decimate_init_f32.c'],
     'control': ['--decimate-source', '@' + FI + 'arm_fir_decimate_f32.c']},
    {'name': 'mve_fir_decimate_fixed_state', 'script': 'run_mve_fir_decimate_fixed_state.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH,
     'paths': [FI + f'arm_fir_decimate{i}_{t}.c' for t in ('q15', 'q31') for i in ('', '_init')],
     'control': ['--datatype', 'q15', '--decimate-source', '@' + FI + 'arm_fir_decimate_q15.c']},
    {'name': 'mve_rfft_table_guards', 'script': 'run_mve_rfft_table_guards.py', 'args': [],
     'opts': FIXED, 'compilers': GCC,
     'paths': [CT + 'arm_common_tables.c', TR + 'arm_rfft_q15.c', TR + 'arm_rfft_q31.c'],
     'control': ['--tables-source', '@' + CT + 'arm_common_tables.c', '--tables-include', '@Include']},
    {'name': 'filter_zero_length', 'script': 'run_filter_zero_length.py', 'args': [],
     'opts': O2_O3, 'compilers': BOTH, 'paths': [FI + f for f in ZERO_LENGTH_FILES],
     'control': [a for f in ('arm_biquad_cascade_df1_f32.c', 'arm_fir_f32.c', 'arm_fir_init_f32.c',
                             'arm_fir_decimate_init_f32.c') for a in ('--source', '@' + FI + f)]},
    mve_tail_loads('f32', [BM + '*_f32.c', BM + '*_u32.c', MA + 'arm_mat_*_f32.c', ST + '*_f32.c'],
                   BM + 'arm_abs_f32.c'),
    mve_tail_loads('fixed', [BM + '*_q7.c', BM + '*_q15.c', BM + '*_q31.c', BM + '*_u8.c', BM + '*_u16.c',
                             MA + 'arm_mat_*_q*.c', ST + 'arm_mse_q*.c'], BM + 'arm_abs_q15.c'),
    mve_tail_loads('f16', [BM + '*_f16.c', CM + 'arm_cmplx_mult_real_f16.c', MA + 'arm_mat_*_f16.c',
                           ST + '*_f16.c', SU + 'arm_q15_to_f16.c'], BM + 'arm_abs_f16.c'),
    mve_tail_loads('remainder', [CM + 'arm_cmplx_mag_f16.c', CM + 'arm_cmplx_mag_squared_f16.c',
                                 MA + 'arm_mat_add_f32.c', MA + 'arm_mat_sub_f32.c', SU + 'arm_float_to_f16.c'],
                   CM + 'arm_cmplx_mag_f16.c'),
]


def own_files(runner):
    stem = runner['script'][len('run_'):-len('.py')]
    return [f'Testing/Regression/{runner["script"]}', f'Testing/Regression/{stem}.c']


def selected(runner, changed):
    patterns = runner['paths'] + own_files(runner) + SHARED
    return any(fnmatch.fnmatchcase(f, p) for f in changed for p in patterns)


PLAN = 'Testing/Regression/fvp_ci_plan.py'


def git_show(rev):
    return subprocess.run(['git', 'show', f'{rev}:{PLAN}'], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout


def load_base(rev):
    """The plan at rev, run in its own module namespace, and its source; raises on any failure."""
    source = git_show(rev)
    module = types.ModuleType('fvp_ci_plan_base')
    module.__file__ = str(REPO / PLAN)
    exec(compile(source, f'{rev}:{PLAN}', 'exec'), module.__dict__)
    return module, source


def assigned_names(node):
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [n for e in node.elts for n in assigned_names(e)]
    raise ValueError(f'unsupported assignment target {ast.dump(node)}')


def selection_inputs(source):
    """Split a plan into the top-level functions, the other non-assignment statements, and the assigned names."""
    functions, others, names = {}, [], set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            if node.name in functions:
                raise ValueError(f'{node.name} is defined twice')
            functions[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(assigned_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            names.update(assigned_names(node.target))
        else:
            others.append(ast.dump(node))
    loaded = {n.id for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)
              for n in ast.walk(f) if isinstance(n, ast.Name)}
    return functions, others, names, loaded


def runner_map(runners):
    if not isinstance(runners, list) or not all(isinstance(r, dict) and isinstance(r.get('name'), str)
                                                for r in runners):
        raise ValueError('RUNNERS is not a list of named entries')
    named = {r['name']: r for r in runners}
    if len(named) != len(runners):
        raise ValueError('RUNNERS has a repeated name')
    return named


def plan_changes(base, base_source):
    """The names of the runners whose entry is new or differs from base's; None when every runner must run."""
    try:
        new_source = (REPO / PLAN).read_text()
        functions, others, names, loaded = selection_inputs(new_source)
        base_functions, base_others, base_names, _ = selection_inputs(base_source)
        if others != base_others or any(functions.get(n) != f for n, f in base_functions.items()):
            return None
        if (names | base_names) & (set(functions) | set(base_functions)):
            return None
        current = sys.modules[__name__]
        for name in (names | base_names) & (loaded | {'SHARED'}):
            if name == 'RUNNERS':
                continue
            if not hasattr(base, name) or not hasattr(current, name) or getattr(base, name) != getattr(current, name):
                return None
        old = runner_map(base.RUNNERS)
        return {n for n, r in runner_map(RUNNERS).items() if old.get(n) != r}
    except Exception:  # anything unexpected selects every runner
        return None


def choose(changed, base_rev):
    if not any(fnmatch.fnmatchcase(f, p) for f in changed for p in SHARED) and PLAN in changed:
        try:
            base, source = load_base(base_rev)
        except Exception as e:  # any failure to load the base selects every runner
            print(f'cannot load {PLAN} at {base_rev}: {e}; selecting every runner', file=sys.stderr)
            return list(RUNNERS)
        edited = plan_changes(base, source)
        if edited is None:
            print(f'{PLAN} differs from {base_rev} outside RUNNERS; selecting every runner', file=sys.stderr)
            return list(RUNNERS)
    else:
        edited = set()
    return [r for r in RUNNERS if r['name'] in edited or selected(r, changed)]


def shards(chosen, count):
    """At most count shards: the runners sorted by name, dealt round-robin."""
    ordered = sorted(chosen, key=lambda r: r['name'])
    used = min(count, len(ordered))
    groups = [ordered[i::used] for i in range(used)]
    return [{'name': f'shard {i + 1} of {used}',
             'clang': any('clang' in r['compilers'] for r in group),
             'upstream': any(bool(r['control']) for r in group),
             'runners': json.dumps([{k: r[k] for k in ('name', 'script', 'args', 'opts', 'compilers', 'control')}
                                    for r in group])}
            for i, group in enumerate(groups)]


def positive(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'not an integer: {text!r}') from None
    if value < 1:
        raise argparse.ArgumentTypeError(f'must be at least 1: {value}')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--all', action='store_true', help='Select every runner')
    scope.add_argument('--changed', type=Path, help='File listing the changed paths, one per line')
    parser.add_argument('--base', help='Revision to compare this file with; required with --changed')
    parser.add_argument('--shards', type=positive, default=4, help='Most jobs to emit (default 4)')
    args = parser.parse_args(argv)
    if args.changed is not None and not args.base:
        parser.error('--changed needs --base')
    if args.all and args.base:
        parser.error('--base applies only with --changed')
    if args.all:
        chosen = RUNNERS
    else:
        changed = [line.strip() for line in args.changed.read_text().splitlines() if line.strip()]
        chosen = choose(changed, args.base)
    print(json.dumps({'include': shards(chosen, args.shards)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
