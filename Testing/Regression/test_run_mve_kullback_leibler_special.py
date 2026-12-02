#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the control verdict of run_mve_kullback_leibler_special.py, and
for the patterns PatternGeneration/StatsClass.py takes from it:
python3 -m unittest Testing/Regression/test_run_mve_kullback_leibler_special.py"""
import functools
import math
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'PatternGeneration'))
import run_mve_kullback_leibler_special as kl  # noqa: E402
import StatsClass as suite  # noqa: E402

TEST_C = (HERE / 'mve_kullback_leibler_special.c').read_text()
TESTS = HERE.parent / 'Source/Tests'
ZERO, MINUS_ZERO, QUARTER, HALF, ONE = 0x0000, 0x8000, 0x3400, 0x3800, 0x3C00
INF, MINUS_INF, QNAN, MINUS_QUARTER = 0x7C00, 0xFC00, 0x7E00, 0xB400
F32 = {'zero': 0x00000000, 'quarter': 0x3E800000, 'half': 0x3F000000, 'smallest': 0x00000001,
       'inf': 0x7F800000, 'max': 0x7F7FFFFF}


@functools.lru_cache(maxsize=None)
def plan(kind):
    return kl.cases(kind)


@functools.lru_cache(maxsize=None)
def rows(kind):
    return kl.base_rows(kind)


def class16(a, b):
    return kl.result('f16', a, b)[0]


def defined(text, name):
    """The value of a #define NAME (number) line."""
    return float(re.search(rf'^#define {name} \(([^)]+)\)$', text, re.M).group(1))


class Model(unittest.TestCase):
    def test_a_zero_in_the_first_vector_gives_nan(self):
        # 0 * logf(pB / 0): 0 * inf, or 0 * NaN for a zero pB.
        for a in (ZERO, MINUS_ZERO):
            for b in (ZERO, MINUS_ZERO, 0x0001, QUARTER, ONE, 0x7BFF, INF, QNAN, MINUS_QUARTER):
                self.assertEqual(class16([a], [b]), kl.NAN, (a, b))
                self.assertEqual(class16([QUARTER, a, HALF], [HALF, b, QUARTER]), kl.NAN, (a, b))
        for b in (F32['zero'], F32['smallest'], F32['quarter'], F32['max']):
            self.assertEqual(kl.result('f32', [F32['zero']], [b])[0], kl.NAN)

    def test_a_zero_in_the_second_vector_gives_plus_infinity(self):
        # pA * logf(0) is -inf for a positive pA, and the sum is negated.
        for b in (ZERO, MINUS_ZERO):
            self.assertEqual(class16([QUARTER], [b]), kl.PLUS_INF)
            self.assertEqual(class16([0x0001], [b]), kl.PLUS_INF)
            self.assertEqual(class16([MINUS_QUARTER], [b]), kl.MINUS_INF)

    def test_negative_quotients_and_nan(self):
        self.assertEqual(class16([QUARTER], [MINUS_QUARTER]), kl.NAN)
        self.assertEqual(class16([MINUS_QUARTER], [QUARTER]), kl.NAN)
        self.assertEqual(class16([MINUS_QUARTER], [MINUS_QUARTER]), kl.FINITE)
        self.assertEqual(class16([QNAN], [QUARTER]), kl.NAN)
        self.assertEqual(class16([QUARTER], [QNAN]), kl.NAN)

    def test_infinities(self):
        # +inf * logf(pB / inf) = +inf * logf(0) = -inf; logf(-0) is -inf as well.
        self.assertEqual(class16([INF], [QUARTER]), kl.PLUS_INF)
        self.assertEqual(class16([INF], [MINUS_QUARTER]), kl.PLUS_INF)
        self.assertEqual(class16([MINUS_INF], [QUARTER]), kl.MINUS_INF)
        self.assertEqual(class16([INF], [INF]), kl.NAN)
        self.assertEqual(class16([QUARTER], [INF]), kl.MINUS_INF)
        self.assertEqual(class16([QUARTER], [MINUS_INF]), kl.NAN)
        # Terms of both infinities sum to NaN in any order.
        self.assertEqual(class16([QUARTER, QUARTER], [ZERO, INF]), kl.NAN)

    def test_a_float16_subnormal_is_finite_and_a_float32_one_overflows_its_quotient(self):
        cls, bits, _ = kl.result('f16', [0x0001], [QUARTER])
        self.assertEqual(cls, kl.FINITE)
        self.assertAlmostEqual(kl.from_bits('f16', bits), -2.0 ** -24 * math.log(0.25 * 2.0 ** 24), delta=2.0 ** -24)
        # 0.25 / 1.4e-45 is beyond float32: logf(+inf) = +inf, and the smallest subnormal times it.
        self.assertEqual(kl.result('f32', [F32['smallest']], [F32['quarter']])[0], kl.MINUS_INF)
        self.assertEqual(kl.result('f32', [0x002AAAAA], [F32['quarter']])[0], kl.FINITE)

    def test_the_float16_kernel_divides_in_float32(self):
        # 65504 / 2^-14 is beyond float16 and well within float32.
        cls, bits, _ = kl.result('f16', [0x0400], [0x7BFF])
        self.assertEqual(cls, kl.FINITE)
        self.assertAlmostEqual(kl.from_bits('f16', bits), -2.0 ** -14 * math.log(65504 * 2.0 ** 14), delta=1e-6)

    def test_ordinary_vectors_follow_the_definition(self):
        for kind in kl.TYPES:
            a, b = rows(kind)[kl.BASE_ROWS + 4 * kl.PROBABILITY_SIZES.index(12)]
            a, b = a[:12], b[:12]
            exact = sum(kl.from_bits(kind, x) * math.log(kl.from_bits(kind, x) / kl.from_bits(kind, y))
                        for x, y in zip(a, b))
            cls, bits, _ = kl.result(kind, a, b)
            self.assertEqual(cls, kl.FINITE)
            self.assertLessEqual(abs(kl.from_bits(kind, bits) - exact),
                                 kl.BOUND[kind]['abs'] + kl.BOUND[kind]['rel'] * abs(exact))

    def test_the_empty_call_is_zero(self):
        for kind in kl.TYPES:
            cls, bits, _ = kl.result(kind, [], [])
            self.assertEqual((cls, kl.from_bits(kind, bits)), (kl.FINITE, 0.0))

    def test_rounding_goes_to_infinity_beyond_the_range(self):
        self.assertEqual(kl.rounded('f16', 65519.0), 65504.0)
        self.assertEqual(kl.rounded('f16', 65520.0), math.inf)
        self.assertEqual(kl.rounded('f32', -1.0e39), -math.inf)
        self.assertEqual(kl.rounded('f16', 2.0 ** -25), 0.0)
        self.assertTrue(math.isnan(kl.rounded('f16', math.nan)))


class Plan(unittest.TestCase):
    def test_special_values_hold_every_kind_of_input(self):
        for kind, (smallest_normal, infinity) in (('f16', (0x0400, 0x7C00)), ('f32', (0x00800000, 0x7F800000))):
            sign = infinity + smallest_normal
            for vector in ('a', 'b'):
                values = kl.SPECIAL[kind][vector]
                self.assertEqual(len(values), len(set(values)))
                self.assertTrue({0, sign, infinity, sign | infinity} <= set(values))
                self.assertTrue(any(0 < v < smallest_normal for v in values))
                self.assertTrue(any(v > infinity and v < sign for v in values), 'NaN')
                self.assertTrue(any(v > sign and v < (sign | infinity) for v in values), 'negative')
                self.assertTrue(any(smallest_normal <= v < infinity for v in values))
        # Either side of the bound of the reciprocal's estimate: 2^13 and 2^14, 2^125 and 2^126.
        self.assertTrue({0x7000, 0x7400} <= set(kl.SPECIAL['f16']['a']))
        self.assertTrue({0x7E000000, 0x7E800000} <= set(kl.SPECIAL['f32']['a']))

    def test_every_pair_meets_every_lane_and_every_tail_position(self):
        for kind in kl.TYPES:
            lanes = kl.LANES[kind]
            shapes = kl.single_shapes(kind)
            self.assertEqual({p for n, p in shapes if n == 2 * lanes - 1}, set(range(2 * lanes - 1)))
            self.assertIn((1, 0), shapes)
            self.assertIn((2 * lanes + 1, 2 * lanes), shapes)
            self.assertTrue(any(n == 2 * lanes + 1 and lanes <= p < 2 * lanes for n, p in shapes))
            singles = [c for c in plan(kind) if len(c[2]) == 1]
            for pair in range(len(kl.pairs(kind))):
                found = {(n, places[0][0]) for n, _, places in singles if places[0][1] == pair}
                # A pair with a finite term near the range has no case; the others have every shape.
                self.assertIn(found, (set(), set(shapes)), (kind, pair))
            self.assertGreater(len({places[0][1] for _, _, places in singles}), 0.95 * len(kl.pairs(kind)))

    def test_probability_vectors_of_every_length_are_normal(self):
        for kind in kl.TYPES:
            ordinary = [c for c in plan(kind) if not c[2]]
            self.assertEqual(sorted(n for n, _, _ in ordinary),
                             sorted(n for n in kl.PROBABILITY_SIZES for _ in range(kl.PROBABILITY_REPEATS)))
            self.assertTrue(set(range(0, 18)) <= set(kl.PROBABILITY_SIZES))
            floor = kl.to_bits(kind, kl.normal_floor(kind))
            for case in ordinary:
                a, b = kl.vectors(kind, rows(kind), case)
                self.assertTrue(all(floor <= v <= kl.to_bits(kind, 1.0) for v in a + b))
                self.assertEqual(kl.expected(kind, rows(kind), case)[0], kl.FINITE)

    def test_cases_hold_every_class_and_two_special_pairs(self):
        for kind in kl.TYPES:
            classes = {kl.expected(kind, rows(kind), c)[0] for c in plan(kind)}
            self.assertEqual(classes, {kl.FINITE, kl.PLUS_INF, kl.MINUS_INF, kl.NAN})
            double = [c for c in plan(kind) if len(c[2]) == 2]
            self.assertGreater(len(double), kl.DOUBLE_CASES // 2)
            self.assertTrue(all(c[2][0][0] != c[2][1][0] for c in double))

    def test_a_finite_reference_stays_clear_of_the_range(self):
        for kind in kl.TYPES:
            for case in plan(kind):
                self.assertLess(kl.result(kind, *kl.vectors(kind, rows(kind), case))[2], kl.SUM_LIMIT[kind])

    def test_a_class_that_depends_on_the_contraction_of_the_sum_is_not_settled(self):
        # 2^126 * logf(2^-126) is beyond float32. Rounded on its own it is -inf, and +inf - inf is NaN; added
        # to the +inf of the term before it without rounding first, it leaves +inf.
        a, b = [0x7E000000, 0x7E800000], [0x7F800000, 0x3F800000]
        self.assertEqual(kl.result('f32', a, b)[0], kl.NAN)
        self.assertEqual(kl.result('f32', a, b, fused=True)[0], kl.MINUS_INF)
        self.assertFalse(kl.settled('f32', a, b))
        self.assertTrue(kl.settled('f32', a[:1], b[:1]))
        self.assertTrue(kl.settled('f32', a[1:], b[1:]))
        for kind in kl.TYPES:
            for case in plan(kind):
                self.assertTrue(kl.settled(kind, *kl.vectors(kind, rows(kind), case)))

    def test_a_float16_pa_above_one_in_the_loop_is_not_held_to_the_bound(self):
        self.assertFalse(kl.bounded('f16', [QUARTER, 0x7000]))
        self.assertFalse(kl.bounded('f16', [0x3C01]))
        for inside in (ONE, QUARTER, 0x0400):
            self.assertTrue(kl.loop_range('f16', inside) and kl.bounded('f16', [inside]))
        for outside in (ZERO, 0x03FF, 0x7400, 0x7BFF, INF, QNAN, MINUS_QUARTER):
            self.assertFalse(kl.loop_range('f16', outside))
            self.assertTrue(kl.bounded('f16', [outside]))
        self.assertTrue(kl.bounded('f32', [0x7E000000]))
        self.assertTrue(kl.loop_range('f32', 0x7E7FFFFF) and not kl.loop_range('f32', 0x7E800000))
        self.assertFalse(kl.loop_range('f32', 0x007FFFFF))
        text = TEST_C[TEST_C.index('static int loop_range'):]
        self.assertTrue('(uint16_t)(pA - 0x0400U) < 0x7000U : pA - 0x00800000U < 0x7E000000U' in text)

    def test_sweeps(self):
        self.assertEqual(kl.sweep_vectors('f16'), 2 * 4 * 65536)
        self.assertEqual(kl.sweep_vectors('f32'), 2 * 4 * 2048 * 4)
        for kind in kl.TYPES:
            self.assertIn(0, kl.SWEEP_FIXED[kind])
            self.assertIn(kl.to_bits(kind, 0.25), kl.SWEEP_FIXED[kind])

    def test_header(self):
        text = kl.header()
        for kind in kl.TYPES:
            tag = kind.upper()
            self.assertTrue(f'#define KLS_{tag}_CASE_COUNT {len(plan(kind))}U' in text)
            self.assertTrue(f'#define KLS_{tag}_SWEEP_VECTORS {kl.sweep_vectors(kind)}U' in text)
            body = re.search(rf'KLS_{tag}_CASES\[\] = \{{\n(.*?)\n\}};', text, re.S).group(1)
            self.assertEqual(len(body.splitlines()), len(plan(kind)))
            self.assertEqual(len(re.search(rf'KLS_{tag}_PAIRS\[(\d+)\]\[2\] = \{{\n(.*?)\n\}};', text, re.S)
                                 .group(2).splitlines()), len(kl.pairs(kind)))
        n, base, places = plan('f16')[0]
        cls, bits = kl.expected('f16', rows('f16'), plan('f16')[0])
        self.assertTrue(f'    {{{n}U, {base}U, {{{places[0][0]}U, {kl.NONE}U}}, {{{places[0][1]}U, {kl.NONE}U}}, {cls}U, '
                        f'1U, 0x{bits:04X}U}}' in text)

    def test_bounds_are_the_ones_of_arms_suites(self):
        f16 = (TESTS / 'StatsTestsF16.cpp').read_text()
        self.assertEqual(defined(f16, 'REL_KULLBACK_ERROR'), kl.BOUND['f16']['rel'])
        self.assertEqual(defined(f16, 'ABS_KULLBACK_ERROR'), kl.BOUND['f16']['abs'])
        self.assertTrue('ASSERT_CLOSE_ERROR(ref,output,ABS_KULLBACK_ERROR,REL_KULLBACK_ERROR);' in f16)
        self.assertEqual(defined((TESTS / 'StatsTestsF32.cpp').read_text(), 'REL_ERROR'), kl.BOUND['f32']['rel'])
        self.assertLess(kl.BOUND['f32']['abs'], kl.BOUND['f32']['rel'])


class Control(unittest.TestCase):
    PASS = kl.pass_line('helium')
    F16 = 'FAIL: arm_kullback_leibler_f16 2400 of 3988 cases, 300000 of 524288 sweep vectors'
    F32 = 'FAIL: arm_kullback_leibler_f32 1200 of 2304 cases, 30000 of 65536 sweep vectors'

    def test_lines_are_the_ones_the_image_prints(self):
        self.assertTrue('printf("FAIL: %s %u of %u cases, %u of %u sweep vectors\\n"' in TEST_C)
        self.assertTrue('printf("PASS: %u Kullback-Leibler cases, %u sweep vectors (" IMAGE ")\\n"' in TEST_C)
        self.assertRegex(self.PASS, r'^PASS: \d+ Kullback-Leibler cases, \d+ sweep vectors \(helium\)$')
        self.assertTrue(kl.FAIL_SUMMARY.fullmatch(self.F16))

    def test_helium_must_report_each_replaced_kernel(self):
        both = ['f16', 'f32']
        self.assertIsNone(kl.control_verdict('helium', f'{self.F16}\n{self.F32}\n', both, self.PASS))
        self.assertIn('expected', kl.control_verdict('helium', f'{self.F16}\n', both, self.PASS))
        self.assertIsNone(kl.control_verdict('helium', f'{self.F16}\n', ['f16'], self.PASS))
        self.assertIn('expected', kl.control_verdict('helium', f'{self.F16}\n{self.F32}\n', ['f16'], self.PASS))
        self.assertIn('expected', kl.control_verdict('helium', '', both, self.PASS))

    def test_helium_must_fail_in_the_cases_and_in_the_sweeps(self):
        for line in ('FAIL: arm_kullback_leibler_f16 0 of 3988 cases, 300000 of 524288 sweep vectors',
                     'FAIL: arm_kullback_leibler_f16 2400 of 3988 cases, 0 of 524288 sweep vectors'):
            self.assertIn('did not fail', kl.control_verdict('helium', line + '\n', ['f16'], self.PASS))

    def test_helium_refuses_a_pass_line_and_any_other_fail_line(self):
        self.assertEqual(kl.control_verdict('helium', f'{self.F16}\n{self.PASS}\n', ['f16'], self.PASS),
                         'reported PASS')
        for other in ('FAIL: HardFault (helium)',
                      'FAIL: 3 cases where the model here and the runner\'s differ in class'):
            self.assertIn('unexpected FAIL lines',
                          kl.control_verdict('helium', f'{self.F16}\n{other}\n', ['f16'], self.PASS))

    def test_scalar_must_pass(self):
        wanted = kl.pass_line('scalar')
        self.assertIsNone(kl.control_verdict('scalar', f'INFO: x\n{wanted}\n', ['f16', 'f32'], wanted))
        self.assertEqual(kl.control_verdict('scalar', f'{self.F16}\n', ['f16'], wanted), 'did not pass')
        self.assertEqual(kl.control_verdict('scalar', '', ['f16'], wanted), 'did not pass')
        self.assertEqual(kl.control_verdict('scalar', kl.pass_line('helium') + '\n', ['f16'], wanted), 'did not pass')

    def test_scalar_float16_kernel_builds_as_variant_f(self):
        flags = kl.scalar_kernel_flags(['-mcpu=cortex-m55+nomve', '-O3', '-ffast-math'])
        self.assertEqual(flags, ['-mcpu=cortex-m55', '-O3', '-ffast-math', '-DARM_MATH_AUTOVECTORIZE'])


class Suites(unittest.TestCase):
    def test_patterns_on_disk_are_the_generated_ones(self):
        for kind in kl.TYPES:
            for name, text in suite.patterns(kind).items():
                with self.subTest(kind=kind, name=name):
                    self.assertEqual((Path(suite.folder(kind)) / name).read_text(), text)

    def test_every_pair_meets_a_vector_a_tail_and_the_one_element_call(self):
        for kind in kl.TYPES:
            lanes = kl.LANES[kind]
            calls = suite.rows(kind)
            self.assertEqual(len(suite.references(kind, calls)), len(calls))
            for pair in range(len(kl.pairs(kind))):
                found = [(n, position) for n, _, position, p in calls if p == pair]
                if not found:
                    continue
                self.assertTrue(any(n == lanes for n, _ in found))
                self.assertTrue(any(n == 2 * lanes - 1 and position >= lanes for n, position in found))
                self.assertIn((1, 0), found)
                self.assertTrue(any(n == 2 * lanes + 1 and lanes <= position < 2 * lanes for n, position in found))
            # The suite leaves out the float16 pairs with a pA of 2^13, which bounded() does not hold to the bound.
            left_out = {p for p, (a, _) in enumerate(kl.pairs(kind)) if not kl.bounded(kind, [a])}
            self.assertEqual(len(left_out), len(kl.SPECIAL[kind]['b']) if kind == 'f16' else 0)
            self.assertFalse(left_out & {p for _, _, _, p in calls})
            self.assertGreater(len({p for _, _, _, p in calls}), 0.95 * (len(kl.pairs(kind)) - len(left_out)))
            # Each lane of the vector and each element of the tail takes some pair.
            self.assertEqual({position for n, _, position, _ in calls if n == lanes}, set(range(lanes)))
            self.assertEqual({position for n, _, position, _ in calls if n == 2 * lanes - 1},
                             set(range(lanes, 2 * lanes - 1)))

    def test_suite_bounds_are_the_models(self):
        for kind in kl.TYPES:
            text = (TESTS / f'StatsClass{kind.upper()}.cpp').read_text()
            self.assertEqual(defined(text, 'ABS_ERROR'), kl.BOUND[kind]['abs'])
            self.assertEqual(defined(text, 'REL_ERROR'), kl.BOUND[kind]['rel'])
            self.assertTrue(f'#define MAX_N {kl.MAX_N}U' in text)
            self.assertTrue(f'arm_kullback_leibler_{kind}(a, b, n)' in text)


if __name__ == '__main__':
    unittest.main()
