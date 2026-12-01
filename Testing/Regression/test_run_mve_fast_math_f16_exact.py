#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the control verdict of run_mve_fast_math_f16_exact.py, and for the
patterns of the FastMathClassF16 suite: python3 -m unittest Testing/Regression/test_run_mve_fast_math_f16_exact.py"""
from collections import Counter
import ctypes
import ctypes.util
import math
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'PatternGeneration'))
import run_mve_fast_math_f16_exact as fm  # noqa: E402
import FastMathClassF16 as suite  # noqa: E402

TEST_C = (HERE / 'mve_fast_math_f16_exact.c').read_text()
SUITE_CPP = (HERE.parent / 'Source/Tests/FastMathClassF16.cpp').read_text()
ARM_SUITE_CPP = (HERE.parent / 'Source/Tests/FastMathF16.cpp').read_text()
SUBNORMALS = range(0x0001, 0x0400)
POSITIVE_NORMALS = range(0x0400, 0x7C00)


def bits(value):
    return fm.f16_bits(value)


class Rounding(unittest.TestCase):
    def test_ties_go_to_even_and_overflow_gives_infinity(self):
        self.assertEqual(bits(2049.0), bits(2048.0))
        self.assertEqual(bits(2051.0), bits(2052.0))
        # 65520 is halfway between the largest float16 and 2^16.
        self.assertEqual(bits(65519.99), 0x7BFF)
        self.assertEqual(bits(65520.0), fm.F16_PLUS_INF)
        self.assertEqual(bits(-1e9), fm.F16_MINUS_INF)
        self.assertEqual(bits(math.inf), fm.F16_PLUS_INF)

    def test_underflow_reaches_the_subnormals_then_zero(self):
        self.assertEqual(bits(2.0 ** -24), 0x0001)
        self.assertEqual(bits(2.0 ** -25), 0x0000)
        self.assertEqual(bits(2.0 ** -25 * 1.001), 0x0001)

    def test_classify(self):
        expected = {0x0000: fm.FINITE, 0x8000: fm.FINITE, 0x0001: fm.FINITE, 0x7BFF: fm.FINITE, 0xFBFF: fm.FINITE,
                    0x7C00: fm.PLUS_INF, 0xFC00: fm.MINUS_INF, 0x7C01: fm.NAN, 0x7E00: fm.NAN, 0xFFFF: fm.NAN}
        for pattern, kind in expected.items():
            self.assertEqual(fm.classify(pattern), kind, hex(pattern))


class Model(unittest.TestCase):
    def test_log_special_inputs(self):
        self.assertEqual(fm.log_reference(0x0000), fm.F16_MINUS_INF)
        self.assertEqual(fm.log_reference(0x8000), fm.F16_MINUS_INF)
        self.assertEqual(fm.log_reference(0x7C00), fm.F16_PLUS_INF)
        for negative in (0x8001, 0x83FF, 0x8400, 0xBC00, 0xFBFF, 0xFC00):
            self.assertEqual(fm.classify(fm.log_reference(negative)), fm.NAN, hex(negative))
        for nan in (0x7C01, 0x7E00, 0x7FFF, 0xFE00, 0xFFFF):
            self.assertEqual(fm.classify(fm.log_reference(nan)), fm.NAN, hex(nan))
        self.assertEqual(fm.log_reference(0x3C00), 0x0000)

    def test_log_of_a_subnormal_is_finite_and_below_the_smallest_normal(self):
        self.assertEqual(fm.log_reference(0x0001), bits(-24 * math.log(2.0)))
        smallest_normal = fm.f16_from_bits(fm.log_reference(0x0400))
        for pattern in SUBNORMALS:
            value = fm.f16_from_bits(fm.log_reference(pattern))
            self.assertTrue(-16.65 < value <= smallest_normal, hex(pattern))

    def test_log_classes_of_every_input(self):
        counts = Counter(fm.classify(fm.log_reference(b)) for b in range(65536))
        # NaN: every negative but -0, and the positive NaN patterns.
        self.assertEqual(counts, {fm.FINITE: 0x7BFF, fm.PLUS_INF: 1, fm.MINUS_INF: 2, fm.NAN: 0x7FFF + 0x3FF})

    def test_exp_overflow_threshold(self):
        self.assertEqual(fm.f16_from_bits(0x498C), 11.09375)
        self.assertEqual(fm.classify(fm.exp_reference(0x498B)), fm.FINITE)
        self.assertEqual(fm.exp_reference(0x498C), fm.F16_PLUS_INF)
        self.assertEqual(fm.exp_reference(0x7BFF), fm.F16_PLUS_INF)
        self.assertEqual(fm.exp_reference(0x7C00), fm.F16_PLUS_INF)
        for pattern in range(0x498C, 0x7C01):
            self.assertEqual(fm.exp_reference(pattern), fm.F16_PLUS_INF, hex(pattern))

    def test_exp_underflow_and_special_inputs(self):
        self.assertEqual(fm.exp_reference(0xFC00), 0x0000)
        self.assertEqual(fm.exp_reference(0xFBFF), 0x0000)
        self.assertEqual(fm.exp_reference(bits(-17.375)), 0x0000)
        self.assertEqual(fm.exp_reference(bits(-17.25)), 0x0001)
        self.assertEqual(fm.exp_reference(0x0000), 0x3C00)
        self.assertEqual(fm.exp_reference(0x8000), 0x3C00)
        for nan in (0x7C01, 0x7E00, 0xFE00, 0xFFFF):
            self.assertEqual(fm.classify(fm.exp_reference(nan)), fm.NAN, hex(nan))

    def test_exp_classes_of_every_input(self):
        counts = Counter(fm.classify(fm.exp_reference(b)) for b in range(65536))
        self.assertEqual(counts, {fm.FINITE: 65536 - 2 * 0x3FF - (0x7C01 - 0x498C), fm.PLUS_INF: 0x7C01 - 0x498C,
                                  fm.NAN: 2 * 0x3FF})

    def test_host_libm_agrees_with_the_model(self):
        name = ctypes.util.find_library('m')
        if name is None:
            self.skipTest('no C math library to compare with')
        libm = ctypes.CDLL(name)
        for function, reference in ((libm.logf, fm.log_reference), (libm.expf, fm.exp_reference),
                                    (libm.tanhf, fm.tanh_reference)):
            function.restype, function.argtypes = ctypes.c_float, [ctypes.c_float]
            for pattern in range(65536):
                value = function(fm.f16_from_bits(pattern))
                host, model = (fm.QNAN if math.isnan(value) else bits(value)), reference(pattern)
                self.assertEqual(fm.classify(host), fm.classify(model), hex(pattern))
                if fm.classify(model) == fm.FINITE:
                    # The model rounds once from double, libm's float result is rounded a second time.
                    self.assertLessEqual(abs((host & 0x7FFF) - (model & 0x7FFF)), 1, hex(pattern))

    def test_tanh_keeps_the_sign_and_is_one_from_the_threshold(self):
        self.assertEqual(fm.TANH_ONE, 0x4482)
        self.assertEqual(fm.f16_from_bits(fm.TANH_ONE), 4.5078125)
        self.assertEqual(fm.tanh_reference(fm.TANH_ONE - 1), 0x3BFF)
        for magnitude in range(0x7C01):
            positive, negative = fm.tanh_reference(magnitude), fm.tanh_reference(magnitude | 0x8000)
            self.assertEqual(negative, positive | 0x8000, hex(magnitude))
            self.assertEqual(positive == 0x3C00, magnitude >= fm.TANH_ONE, hex(magnitude))
            self.assertLessEqual(positive, 0x3C00, hex(magnitude))
        self.assertEqual([fm.tanh_reference(b) for b in (0x0000, 0x8000, 0x0001, 0x8001, 0x7C00, 0xFC00)],
                         [0x0000, 0x8000, 0x0001, 0x8001, 0x3C00, 0xBC00])
        for nan in (0x7C01, 0x7E00, 0x7FFF, 0xFC01, 0xFE00, 0xFFFF):
            self.assertEqual(fm.classify(fm.tanh_reference(nan)), fm.NAN, hex(nan))
        self.assertIn('((ref & 0x7FFFU) == 0x3C00U) == ((in & 0x7FFFU) >= FM16_TANH_ONE)', TEST_C)
        self.assertIn('((ref ^ in) & 0x8000U) == 0U', TEST_C)

    def test_class_table_packs_four_inputs_to_a_byte(self):
        for reference in fm.REFERENCES:
            table = fm.class_table(reference)
            self.assertEqual(len(table), 16384)
            for pattern in (0x0000, 0x0001, 0x0003, 0x3C00, 0x498B, 0x498C, 0x7C00, 0x7C01, 0x8000, 0xFC00, 0xFFFF):
                unpacked = (table[pattern >> 2] >> ((pattern & 3) * 2)) & 3
                self.assertEqual(unpacked, fm.classify(reference(pattern)), hex(pattern))


class CasePlan(unittest.TestCase):
    PLAN = fm.cases()

    def test_every_function_has_its_edges_and_every_block_size(self):
        self.assertEqual(len(self.PLAN), 32)
        for fn in (fm.VLOG, fm.VEXP):
            mine = [(name, values) for name, f, values in self.PLAN if f == fn]
            self.assertEqual([len(v) for _, v in mine[1:]], fm.SIZES)
            self.assertEqual(set(mine[0][1]), set(fm.EDGES[fn]()))
        self.assertEqual({0, 1, 7, 8, 9}, {0, 1, 7, 8, 9} & set(fm.SIZES))
        self.assertTrue({n % fm.LANES for n in fm.SIZES} >= set(range(fm.LANES)))

    def test_edges_meet_the_helium_loop(self):
        for name, fn, values in self.PLAN:
            if name.endswith('edges'):
                self.assertEqual(len(values) % fm.LANES, 0, name)
        self.assertEqual(len(fm.vector_lanes(list(range(8)))), 8)
        self.assertEqual(fm.vector_lanes(list(range(11))), list(range(11)) + list(range(5)))

    def test_log_edges_hold_every_kind_of_input(self):
        edges = set(fm.log_edges())
        self.assertTrue({0x0000, 0x8000, 0x7C00, 0xFC00, 0x0001, 0x03FF, 0x0400, 0x7BFF} <= edges)
        self.assertTrue(any(e in SUBNORMALS for e in edges) and any(e in POSITIVE_NORMALS for e in edges))
        self.assertTrue(any(fm.classify(e) == fm.NAN and e < 0x8000 for e in edges))
        self.assertTrue(any(fm.classify(e) == fm.NAN and e > 0x8000 for e in edges))
        self.assertTrue(any(e & 0x8000 and (e & 0x7C00) == 0 and e != 0x8000 for e in edges))
        self.assertEqual({fm.classify(fm.log_reference(e)) for e in edges},
                         {fm.FINITE, fm.PLUS_INF, fm.MINUS_INF, fm.NAN})

    def test_exp_edges_straddle_overflow_and_underflow(self):
        edges = set(fm.exp_edges())
        self.assertTrue({0x498B, 0x498C, 0x7C00, 0xFC00, 0x7BFF, 0xFBFF, 0x0000, 0x8000} <= edges)
        references = {e: fm.exp_reference(e) for e in edges}
        self.assertEqual({fm.classify(r) for r in references.values()}, {fm.FINITE, fm.PLUS_INF, fm.NAN})
        negative = [r for e, r in references.items() if e & 0x8000 and fm.classify(r) == fm.FINITE]
        self.assertTrue(any(r == 0 for r in negative))
        self.assertTrue(any(0 < r < 0x0400 for r in negative))
        self.assertTrue(any(r >= 0x0400 for r in negative))

    def test_header_matches_the_plan(self):
        text = fm.header(self.PLAN, 'helium')
        self.assertIn('#define FM16_OUTSIDE_LIMIT {0U, 1589U, 14359U}\n', text)
        self.assertIn('#define FM16_OUTSIDE_LIMIT {11U, 0U, 0U}\n', fm.header(self.PLAN, 'scalar'))
        self.assertIn('#define FM16_CASE_COUNT 32U', text)
        self.assertIn('#define FM16_MAX_N 255U', text)
        self.assertIn('#define FM16_BOUND_ABS 0.001\n', text)
        self.assertIn('#define FM16_BOUND_REL 0.001\n', text)
        self.assertIn('#define FM16_TANH_ABS 0.001\n', text)
        self.assertIn('#define FM16_TANH_REL 0.04\n', text)
        self.assertIn('#define FM16_TANH_ONE 0x4482U\n', text)
        total = sum(len(v) for _, _, v in self.PLAN)
        self.assertIn(f'static const uint16_t FM16_IN[{total}]', text)
        self.assertEqual(text.count('{"arm_vlog_f16 '), 16)
        self.assertEqual(text.count('{"arm_vexp_f16 '), 16)
        for name in ('FM16_LOG_CLASS', 'FM16_EXP_CLASS'):
            body = text.split(f'{name}[16384] = {{')[1].split('};')[0]
            self.assertEqual(len(re.findall(r'0x[0-9A-F]{2}', body)), 16384)


class Bound(unittest.TestCase):
    def test_bound_is_the_one_of_arms_suite(self):
        for source in (ARM_SUITE_CPP, SUITE_CPP):
            self.assertEqual(float(re.search(r'#define ABS_ERROR \((.*?)\)', source).group(1)), fm.BOUND['abs'])
            self.assertEqual(float(re.search(r'#define REL_ERROR \((.*?)\)', source).group(1)), fm.BOUND['rel'])
        self.assertIn('ASSERT_CLOSE_ERROR(ref,output,ABS_ERROR,REL_ERROR);', ARM_SUITE_CPP)
        self.assertIn('FM16_BOUND_ABS + FM16_BOUND_REL * fabs(ref)', TEST_C)

    def test_tanh_bound_has_arms_absolute_term_and_none_at_one(self):
        self.assertEqual(fm.TANH_BOUND['abs'], fm.BOUND['abs'])
        self.assertGreater(fm.TANH_BOUND['rel'], fm.BOUND['rel'])
        self.assertIn('(ref & 0x7FFFU) == 0x3C00U ? 0.0 : FM16_TANH_ABS + FM16_TANH_REL * fabs(', TEST_C)
        # The sigmoid SVM is held to the same tolerance, and takes each of its three vtanhq_f16 calls.
        self.assertIn('tanh_ends(ref, &lo, &hi);', TEST_C)
        self.assertIn('static const uint32_t rows[] = {4U, 2U, 1U};', TEST_C)
        self.assertEqual(fm.SIGMOID, 'SVMFunctions/arm_svm_sigmoid_predict_f16.c')
        self.assertTrue((HERE.parents[1] / 'Source' / fm.SIGMOID).is_file())

    def test_outside_limits_cover_only_the_inputs_not_held_to_the_bound(self):
        self.assertEqual(sorted(fm.OUTSIDE_LIMIT), sorted(image for image, _ in fm.BUILDS))
        # Helium arm_vlog_f16 and the scalar arm_vexp_f16 are held to the bound on every input.
        self.assertEqual(fm.OUTSIDE_LIMIT['helium'][fm.VLOG], 0)
        self.assertEqual(fm.OUTSIDE_LIMIT['scalar'][fm.VEXP], 0)
        self.assertIn('over_limit[fn] = outside[fn] > outside_limit[fn];', TEST_C)


class Control(unittest.TestCase):
    FAIL = 'FAIL: {} 3 of 16 cases (40 elements), 33793 of 65536 sweep inputs'
    EVERY = ['arm_vexp_f16.c', 'arm_vlog_f16.c', fm.HEADER]
    HELIUM = ('arm_vlog_f16', 'arm_vexp_f16', 'vlogq_f16', 'vtanhq_f16', 'arm_svm_sigmoid_predict_f16')
    WANTED = 'arm_svm_sigmoid_predict_f16, arm_vexp_f16, arm_vlog_f16, vlogq_f16, vtanhq_f16'

    def log(self, *names, passed=None):
        lines = ['== image', 'INFO: arm_vlog_f16 sweep: 0 finite results outside the bound'] + [
            self.FAIL.format(n) for n in names]
        return '\n'.join(lines + ([passed] if passed else [])) + '\n'

    def test_lines_are_the_ones_the_image_prints(self):
        self.assertIn('"FAIL: %s %u of %u cases (%u elements), %u of 65536 sweep inputs\\n"', TEST_C)
        self.assertIn('"PASS: %u float16 fast math cases, %u sweeps of 65536 inputs (" IMAGE ")\\n"', TEST_C)
        self.assertEqual(fm.pass_line(32, 'helium'), 'PASS: 32 float16 fast math cases, 5 sweeps of 65536 inputs (helium)')
        self.assertEqual(fm.pass_line(32, 'scalar'), 'PASS: 32 float16 fast math cases, 3 sweeps of 65536 inputs (scalar)')
        for name in self.HELIUM:
            self.assertIn(f'"{name}"', TEST_C)
        self.assertIn('#define SWEEPS 5U', TEST_C)
        self.assertIn('#define SWEEPS 3U', TEST_C)

    def test_what_each_upstream_file_breaks(self):
        self.assertEqual(fm.control_failures(self.EVERY, 'helium'), sorted(self.HELIUM))
        self.assertEqual(fm.control_failures(self.EVERY, 'scalar'), ['arm_vlog_f16'])
        # The plain C sigmoid SVM takes tanhf, not the header.
        self.assertEqual(fm.control_failures([fm.HEADER], 'scalar'), [])
        self.assertEqual(fm.control_failures([fm.HEADER], 'helium'),
                         ['arm_svm_sigmoid_predict_f16', 'arm_vexp_f16', 'vlogq_f16', 'vtanhq_f16'])
        self.assertEqual(fm.control_failures(['arm_vlog_f16.c'], 'helium'), ['arm_vlog_f16'])
        # arm_vexp_f16.c is the upstream file: on its own it breaks nothing.
        self.assertEqual(fm.control_failures(['arm_vexp_f16.c'], 'helium'), [])

    SELF_CHECK = "FAIL: 1 references outside the model's class, 0 float16 conversions"

    def test_helium_control_needs_every_broken_function(self):
        expected = fm.pass_line(32, 'helium')
        log = self.log(*self.HELIUM)
        self.assertIsNone(fm.control_verdict('helium', log, self.EVERY, expected))
        self.assertEqual(fm.control_verdict('helium', self.log('arm_vlog_f16', 'vlogq_f16'), self.EVERY, expected),
                         f'failures reported for arm_vlog_f16, vlogq_f16, expected {self.WANTED}')
        # The functions of the first version of this test alone are not enough.
        self.assertEqual(fm.control_verdict('helium', self.log(*self.HELIUM[:3]), self.EVERY, expected),
                         f'failures reported for arm_vexp_f16, arm_vlog_f16, vlogq_f16, expected {self.WANTED}')
        self.assertEqual(fm.control_verdict('helium', '', self.EVERY, expected),
                         f'failures reported for nothing, expected {self.WANTED}')
        self.assertEqual(fm.control_verdict('helium', self.log(), self.EVERY, expected),
                         f'failures reported for nothing, expected {self.WANTED}')

    def test_helium_control_refuses_a_pass_line(self):
        expected = fm.pass_line(32, 'helium')
        log = self.log(*self.HELIUM)
        self.assertEqual(fm.control_verdict('helium', log + expected + '\n', self.EVERY, expected), 'reported PASS')
        self.assertEqual(fm.control_verdict('helium', self.log(passed=expected), self.EVERY, expected),
                         'reported PASS')
        self.assertEqual(fm.control_verdict('helium', log + 'PASS: anything\n', self.EVERY, expected),
                         'reported PASS')

    def test_helium_control_refuses_any_other_fail_line(self):
        expected = fm.pass_line(32, 'helium')
        log = self.log(*self.HELIUM)
        # The image's own checks failed: its references or its float16 conversions, not the kernels.
        self.assertEqual(fm.control_verdict('helium', log + self.SELF_CHECK + '\n', self.EVERY, expected),
                         f'unexpected FAIL lines: {[self.SELF_CHECK]}')
        self.assertIn('"FAIL: %u references outside the model\'s class, %u float16 conversions\\n"', TEST_C)
        for stray in ('FAIL: arm_vlog_f16 3 of 16 cases', 'FAIL:', 'FAIL: target reported a HardFault'):
            self.assertEqual(fm.control_verdict('helium', log + stray + '\n', self.EVERY, expected),
                             f'unexpected FAIL lines: {[stray]}', stray)
        # A function the replaced files do not break fails, or one fails twice.
        self.assertEqual(fm.control_verdict('helium', log, [fm.HEADER], expected),
                         f'failures reported for {self.WANTED}, '
                         'expected arm_svm_sigmoid_predict_f16, arm_vexp_f16, vlogq_f16, vtanhq_f16')
        self.assertEqual(fm.control_verdict('helium', log + self.FAIL.format('nosuch') + '\n', self.EVERY, expected),
                         'failures reported for arm_svm_sigmoid_predict_f16, arm_vexp_f16, arm_vlog_f16, nosuch, '
                         f'vlogq_f16, vtanhq_f16, expected {self.WANTED}')
        self.assertIsNotNone(fm.control_verdict('helium', log + self.FAIL.format('arm_vlog_f16') + '\n', self.EVERY,
                                                expected))
        # Indented detail lines are not verdict lines.
        detail = '  arm_vlog_f16 edges [0] in 0x0000: reference 0xFC00, got 0xC933\n'
        self.assertIsNone(fm.control_verdict('helium', detail + log, self.EVERY, expected))

    def test_scalar_control(self):
        expected = fm.pass_line(32, 'scalar')
        self.assertIsNone(fm.control_verdict('scalar', self.log('arm_vlog_f16'), self.EVERY, expected))
        self.assertEqual(fm.control_verdict('scalar', self.log(passed=expected), self.EVERY, expected),
                         'reported PASS')
        self.assertEqual(fm.control_verdict('scalar', self.log('arm_vlog_f16', 'arm_vexp_f16'), self.EVERY, expected),
                         'failures reported for arm_vexp_f16, arm_vlog_f16, expected arm_vlog_f16')
        self.assertEqual(fm.control_verdict('scalar', self.log('arm_vlog_f16') + self.SELF_CHECK + '\n', self.EVERY,
                                            expected), f'unexpected FAIL lines: {[self.SELF_CHECK]}')
        # The header alone leaves the plain C paths as they are: the scalar image must pass.
        self.assertIsNone(fm.control_verdict('scalar', self.log(passed=expected), [fm.HEADER], expected))
        self.assertEqual(fm.control_verdict('scalar', self.log('arm_vlog_f16'), [fm.HEADER], expected), 'did not pass')
        self.assertEqual(fm.control_verdict('scalar', '', [fm.HEADER], expected), 'did not pass')
        self.assertEqual(fm.control_verdict('scalar', self.log(passed=fm.pass_line(32, 'helium')), [fm.HEADER],
                                            expected), 'did not pass')
        self.assertEqual(fm.control_verdict('scalar', self.log(passed=expected) + self.SELF_CHECK + '\n',
                                            [fm.HEADER], expected), 'did not pass')
        self.assertEqual(fm.control_verdict('scalar', self.log(passed=expected) + expected + '\n', [fm.HEADER],
                                            expected), 'did not pass')

    def test_scalar_kernels_build_as_variant_f(self):
        flags = fm.scalar_kernel_flags(['-mcpu=cortex-m55+nomve', '-mthumb', '-O3', '-ffast-math'])
        self.assertEqual(flags, ['-mcpu=cortex-m55', '-mthumb', '-O3', '-ffast-math', '-DARM_MATH_AUTOVECTORIZE'])


class SuitePatterns(unittest.TestCase):
    def test_patterns_on_disk_are_the_generated_ones(self):
        files = suite.patterns()
        self.assertEqual(sorted(files), sorted(p.name for p in Path(suite.FOLDER).iterdir()))
        for name, text in files.items():
            self.assertEqual((Path(suite.FOLDER) / name).read_text(), text, name)

    def test_every_input_meets_a_vector_and_a_tail(self):
        for fn in (fm.VLOG, fm.VEXP):
            count = len(fm.EDGES[fn]())
            plan = suite.rows(count)
            self.assertTrue(all(n >= 0 and 0 <= start and start + n <= count for n, start in plan))
            for n in (1, fm.LANES):
                self.assertEqual(sorted(start for size, start in plan if size == n), list(range(count - n + 1)))
            sizes = {n for n, _ in plan}
            self.assertIn(0, sizes)
            self.assertTrue({n % fm.LANES for n in sizes} >= set(range(fm.LANES)))
            self.assertTrue(max(sizes) <= 64)
            self.assertEqual(len(suite.references(fn, fm.EDGES[fn](), plan)), sum(n for n, _ in plan))

    def test_suite_holds_to_the_bound_only_where_every_path_meets_it(self):
        self.assertIn('return (uint16_t)(in - 0x0400U) >= 0x7800U;', SUITE_CPP)
        self.assertIn('return (in & 0x8000U) != 0U || in == 0U;', SUITE_CPP)
        self.assertIn('return vector || (uint16_t)(in - 0x0400U) >= 0x7800U;', TEST_C)
        self.assertIn('return !vector || (in & 0x8000U) != 0U || in == 0U;', TEST_C)


if __name__ == '__main__':
    unittest.main()
