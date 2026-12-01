#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the control verdict of run_mve_svm_predict_exact.py, and for the
patterns of the SVMExactF32 and SVMExactF16 suites:
python3 -m unittest Testing/Regression/test_run_mve_svm_predict_exact.py"""
from collections import Counter
from pathlib import Path
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'PatternGeneration'))
import run_mve_svm_predict_exact as svm  # noqa: E402
import SVMExact as suite  # noqa: E402

TEST_C = (HERE / 'mve_svm_predict_exact.c').read_text()
SUITE_CPP = {t: (HERE.parent / 'Source/Tests' / f'SVMExact{t.upper()}.cpp').read_text() for t in svm.TYPES}
CASES = svm.cases()
ALL = tuple((k, t) for t in svm.TYPES for k in svm.KINDS)
# What the unmodified upstream kernels measured on Corstone-300 (Arm GNU 14.3.1 and ATfE 20.1.0, -O2 and -O3):
# cases that read past the dual coefficients and cases with a wrong class, of the kernel's cases.
UPSTREAM = {('linear', 'f32'): (0, 0, 1566), ('polynomial', 'f32'): (1146, 0, 1566), ('rbf', 'f32'): (990, 0, 1350),
            ('sigmoid', 'f32'): (990, 58, 1350), ('linear', 'f16'): (0, 0, 1566),
            ('polynomial', 'f16'): (1530, 0, 1566), ('rbf', 'f16'): (1326, 0, 1350),
            ('sigmoid', 'f16'): (1326, 58, 1350)}


def upstream_log(replaced=ALL, types=svm.TYPES):
    """The lines the Helium image prints with the given upstream kernels."""
    lines = ['FAIL: arm_svm_polynomial_predict_f32 1 vectors of 1, dense, intercept -4/2: reads past pDualCoef, '
             'address 0x70020fdc, pc 0x10000c9e',
             'FAIL: arm_svm_sigmoid_predict_f32 3 vectors of 1, dense, intercept 3/2: class 22, expected 11']
    for (kind, kind_type), (past, wrong, total) in UPSTREAM.items():
        if (kind, kind_type) not in replaced or kind_type not in types:
            continue
        name = f'arm_svm_{kind}_predict_{kind_type}'
        if past:
            lines.append(f'FAIL: {name} {past} of {total} cases read past pDualCoef')
        if wrong:
            lines.append(f'FAIL: {name} {wrong} of {total} cases give a wrong class')
    return '\n'.join(lines) + '\n'


class Model(unittest.TestCase):
    def test_generator(self):
        rng = svm.Generator(1)
        self.assertEqual(rng.word(), 0x00042021)
        self.assertEqual(svm.Generator(0).word(), 0x00042021)
        self.assertEqual([svm.Generator(7).pick((5, 6, 7)) for _ in range(2)], [svm.Generator(7).pick((5, 6, 7))] * 2)

    def test_a_set(self):
        s = svm.input_set('sigmoid', 3, 3, True)
        self.assertEqual(s, svm.Set('sigmoid', 3, 3, True, 1, 16, 0, [-1, 0, 0], [-1, -1, 1],
                                    [0, -1, -1, 32, -1, 1, 32, 0, 0], [1, -1, -1]))
        self.assertEqual(svm.input_set('rbf', 2, 2),
                         svm.Set('rbf', 2, 2, False, 1, 0, 0, [1, -1], [1, -1], [1, 3, 1, -5], [0, 0]))
        self.assertEqual(svm.input_set('linear', 0, 4).sv, [])
        self.assertNotEqual(svm.input_set('linear', 5, 4), svm.input_set('linear', 5, 4, True))

    def test_inputs_are_small_integers(self):
        for kind in svm.KINDS:
            for count in svm.COUNTS:
                for dim in svm.DIMS:
                    for hot in (False, True):
                        s = svm.input_set(kind, count, dim, hot)
                        self.assertIn(s.x[0], (-1, 1))
                        self.assertEqual((len(s.x), len(s.dual), len(s.sv), len(s.k)), (dim, count, count * dim, count))
                        for v in s.x + s.dual + s.sv + [s.gamma, s.coef0, s.degree]:
                            self.assertIsInstance(v, int)
                            self.assertLessEqual(abs(v), 127)
                        self.assertLessEqual(set(s.dual), {-2, -1, 1, 2} if kind in svm.EXACT else {-1, 1})

    def test_kernel_values_follow_from_the_inputs(self):
        seen = {kind: set() for kind in svm.KINDS}
        for key in {svm.set_key(c) for c in CASES}:
            s = svm.input_set(*key)
            values = [svm.kernel_value(s, row) for row in range(s.count)]
            self.assertEqual(values, s.k, key)
            seen[s.kind] |= set(values)
            if s.hot:
                self.assertNotIn(0, values)
        self.assertEqual(seen['rbf'], {0, 1})
        self.assertEqual(seen['sigmoid'], {-1, 0, 1})
        self.assertEqual(seen['linear'], {-3, -2, -1, 1, 2, 3})
        self.assertEqual(seen['polynomial'], {-27, -3, -1, 1, 3, 9, 27})

    def test_kernel_value_rejects_what_the_model_cannot_decide(self):
        near = svm.Set('rbf', 1, 2, False, 1, 0, 0, [1, -1], [1], [1, 0], [0])
        with self.assertRaises(ValueError):
            svm.kernel_value(near, 0)
        soft = svm.Set('sigmoid', 1, 1, False, 1, 0, 0, [1], [1], [2], [1])
        with self.assertRaises(ValueError):
            svm.kernel_value(soft, 0)

    def test_every_sum_is_exact_in_float16(self):
        # Any order of summation, with or without fused multiply-add: every partial sum is an integer (rbf and
        # sigmoid: or an integer and a half) below the first one float16 cannot hold.
        for case in CASES:
            dots, sums = svm.magnitude(case)
            self.assertLess(dots, svm.EXACT_LIMIT)
            self.assertLess(sums, svm.EXACT_LIMIT if case.kind in svm.EXACT else 32, case)

    def test_decision_values(self):
        seen = Counter((c.kind in svm.EXACT, c.hot >= 0, svm.decision2(c)) for c in CASES)
        self.assertEqual(seen, {(True, False, 2): 432, (True, False, 0): 432, (True, False, -2): 432,
                                (True, True, 2): 918, (True, True, -2): 918,
                                (False, False, 1): 432, (False, False, -1): 432,
                                (False, True, 1): 918, (False, True, -1): 918})
        for case in CASES:
            self.assertEqual(svm.expected(case), int(svm.decision2(case) > 0))
            if case.kind not in svm.EXACT:
                self.assertGreaterEqual(abs(svm.decision2(case)), svm.MARGIN)

    def test_a_lone_coefficient_decides_its_case(self):
        for case in CASES:
            if case.hot < 0:
                continue
            dual = svm.coefficients(case)
            self.assertEqual([d for d in dual if d], [case.coef])
            self.assertEqual(dual[case.hot], case.coef)
            # Without the coefficient the intercept alone gives the other class.
            self.assertNotEqual(int(case.intercept2 > 0), svm.expected(case))
            self.assertEqual(abs(case.coef), 2 if case.kind in svm.EXACT else 1)


class Plan(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(CASES), 5832)
        self.assertEqual(Counter(c.kind for c in CASES), {'linear': 1566, 'polynomial': 1566, 'rbf': 1350,
                                                          'sigmoid': 1350})
        self.assertEqual(len(set(CASES)), len(CASES))
        self.assertEqual(Counter(svm.expected(c) for c in CASES), {0: 3132, 1: 2700})

    def test_every_count_and_remainder_runs(self):
        self.assertEqual(svm.COUNTS, tuple(range(18)))
        for lanes in svm.LANES.values():
            self.assertEqual({d % lanes for d in svm.DIMS}, set(range(lanes)))
            self.assertLessEqual({0, 1, 2}, {d // lanes for d in svm.DIMS})
        self.assertEqual({d % 4 for d in svm.HOT_DIMS}, {3, 0, 1})
        for kind in svm.KINDS:
            dense = {(c.count, c.dim) for c in CASES if c.kind == kind and c.hot < 0}
            self.assertEqual(dense, {(n, d) for n in svm.COUNTS for d in svm.DIMS})
            lone = Counter((c.count, c.dim, c.hot) for c in CASES if c.kind == kind and c.hot >= 0)
            self.assertEqual(lone, {(n, d, p): 2 for n in svm.COUNTS for d in svm.HOT_DIMS for p in range(n)})

    def test_header(self):
        text = svm.header(CASES)
        self.assertIn('#define SVM_MAX_COUNT 17u\n#define SVM_MAX_DIM 17u\n#define SVM_CLASS_0 11\n'
                      '#define SVM_CLASS_1 22\n#define SVM_SET_COUNT 1068u\n#define SVM_CASE_COUNT 5832u\n', text)
        self.assertIn('static const svm_set_t SVM_SETS[1068] = {\n    {0, 0, 0, 1},\n', text)
        self.assertIn('static const svm_case_t SVM_CASES[5832] = {\n    {0, 2, -1, 0, 1},\n    {0, 0, -1, 0, 0},\n'
                      '    {0, -2, -1, 0, 0},\n', text)
        self.assertIn('static const int8_t SVM_POOL[95036] = {\n', text)
        for line in ('enum { K_LINEAR, K_POLYNOMIAL, K_RBF, K_SIGMOID, KINDS };',
                     'enum { G_DUAL, G_SV, G_IN, GUARDS };',
                     'uint8_t kind, count, dim;', 'int16_t intercept2;', 'int8_t hot;', 'int8_t coef;',
                     'uint8_t expected;', 'const int8_t *p = &SVM_POOL[s->offset + 3U];',
                     'const FLOAT gamma = (FLOAT)p[0], coef0 = (FLOAT)p[1];',
                     'CLASS_IDS, p[2],', 'sv[i] = (FLOAT)p[s->dim + s->count + i];',
                     'static const char *const ARRAY_NAME[GUARDS] = {"pDualCoef", "supportVectors", "in"};'):
            self.assertIn(line, TEST_C)
        self.assertEqual(svm.CLASSES, (11, 22))

    def test_header_rejects_an_input_outside_int8(self):
        original = svm.input_set
        svm.input_set = lambda *a: original(*a)._replace(sv=[200] * len(original(*a).sv))
        try:
            with self.assertRaises(ValueError):
                svm.header([c for c in CASES if c.count == 1][:1])
        finally:
            svm.input_set = original

    def test_image_types(self):
        self.assertEqual(svm.image_types('helium', False), ('f32', 'f16'))
        self.assertEqual(svm.image_types('helium', True), ('f32', 'f16'))
        self.assertEqual(svm.image_types('scalar', True), ('f32', 'f16'))
        self.assertEqual(svm.image_types('scalar', False), ('f32',))


class Upstream(unittest.TestCase):
    def test_coefficient_row(self):
        for kind in svm.KINDS:
            for count in svm.COUNTS:
                rows = [svm.coefficient_row(kind, count, row, True) for row in range(count)]
                if kind == 'sigmoid' and count % 4 == 3:
                    self.assertEqual(rows, list(range(count - 1)) + [count - 3])
                else:
                    self.assertEqual(rows, list(range(count)))
                self.assertEqual([svm.coefficient_row(kind, count, row) for row in range(count)], list(range(count)))

    def test_which_counts_read_past_the_dual_coefficients(self):
        for count in svm.COUNTS:
            for kind_type in svm.TYPES:
                self.assertFalse(svm.upstream_reads_past('linear', kind_type, count))
            for kind in ('polynomial', 'rbf', 'sigmoid'):
                self.assertEqual(svm.upstream_reads_past(kind, 'f32', count), count % 4 != 0)
                self.assertEqual(svm.upstream_reads_past(kind, 'f16', count), count != 0)

    def test_wrong_classes(self):
        wrong = [c for c in CASES if svm.expected(c, True) != svm.expected(c)]
        self.assertEqual({c.kind for c in wrong}, {'sigmoid'})
        self.assertEqual({c.count for c in wrong}, {3, 7, 11, 15})
        # The last vector alone: its coefficient is not used at all. Two before it: its coefficient is used
        # twice.
        last = [c for c in CASES if c.kind == 'sigmoid' and c.count % 4 == 3 and c.hot == c.count - 1]
        self.assertEqual(len(last), 24)
        self.assertLessEqual(set(last), set(wrong))
        self.assertEqual(Counter('dense' if c.hot < 0 else c.count - c.hot for c in wrong),
                         {1: 24, 3: 16, 'dense': 18})

    def test_counts_are_the_measured_ones(self):
        for (kind, kind_type), (past, wrong, total) in UPSTREAM.items():
            mine = [c for c in CASES if c.kind == kind]
            self.assertEqual(len(mine), total)
            self.assertEqual(len([c for c in mine if svm.upstream_reads_past(kind, kind_type, c.count)]), past)
            self.assertEqual(len([c for c in mine if svm.expected(c, True) != svm.expected(c)]), wrong)


class Verdict(unittest.TestCase):
    def test_pass_needs_the_line_and_no_failure(self):
        line = svm.pass_line(CASES, svm.TYPES, 'helium')
        self.assertEqual(line, 'PASS: 11664 SVM prediction cases (helium)')
        self.assertEqual(svm.pass_line(CASES, ('f32',), 'scalar'), 'PASS: 5832 SVM prediction cases (scalar)')
        self.assertIn('printf("PASS: %u SVM prediction cases (%s)\\n", passed, SVM_IMAGE);', TEST_C)
        self.assertTrue(svm.passed(line + '\n', 0, CASES, svm.TYPES, 'helium'))
        self.assertFalse(svm.passed(line + '\n', 1, CASES, svm.TYPES, 'helium'))
        self.assertFalse(svm.passed(line + '\nFAIL: x\n', 0, CASES, svm.TYPES, 'helium'))
        self.assertFalse(svm.passed(line + '\n', 0, CASES, ('f32',), 'helium'))
        self.assertFalse(svm.passed(line + '\n', 0, CASES, svm.TYPES, 'scalar'))
        self.assertFalse(svm.passed('', 0, CASES, svm.TYPES, 'helium'))

    def test_control_accepts_the_upstream_defect(self):
        self.assertIsNone(svm.control_verdict(upstream_log(), CASES, svm.TYPES, ALL))
        six = tuple(pair for pair in ALL if pair[0] != 'linear')
        self.assertIsNone(svm.control_verdict(upstream_log(six), CASES, svm.TYPES, six))
        one = (('sigmoid', 'f16'),)
        self.assertIsNone(svm.control_verdict(upstream_log(one), CASES, svm.TYPES, one))
        for text in ('printf("FAIL: %s %u of %u cases read past %s\\n"',
                     'printf("FAIL: %s %u of %u cases give a wrong class\\n"',
                     'printf("FAIL: %s %u vectors of %u, ", KERNEL_NAME[type][s->kind], s->count, s->dim);',
                     'printf("dense");', 'printf("coefficient %d alone", c->hot);',
                     'printf(", intercept %d/2: ", c->intercept2);',
                     'printf("reads past %s, address 0x%08lx, pc 0x%08lx\\n"',
                     'printf("class %ld, expected %ld\\n"'):
            self.assertIn(text, TEST_C)
        self.assertTrue(svm.FIRST_CASE.fullmatch('FAIL: arm_svm_rbf_predict_f16 17 vectors of 8, coefficient 16 alone, '
                                                 'intercept -1/2: class 11, expected 22'))

    def test_control_rejects_anything_else(self):
        log = upstream_log()
        self.assertIn('reported PASS', svm.control_verdict(log + 'PASS: 11664 SVM prediction cases (helium)\n', CASES,
                                                           svm.TYPES, ALL))
        self.assertIn('FAIL summaries', svm.control_verdict(log.replace('58 of', '57 of'), CASES, svm.TYPES, ALL))
        self.assertIn('FAIL summaries', svm.control_verdict(log.replace('1146 of', '1147 of'), CASES, svm.TYPES, ALL))
        self.assertIn('FAIL summaries', svm.control_verdict(upstream_log((('sigmoid', 'f32'),)), CASES, svm.TYPES, ALL))
        self.assertIn('FAIL summaries', svm.control_verdict(log, CASES, svm.TYPES, (('sigmoid', 'f32'),)))
        self.assertIn('FAIL summaries', svm.control_verdict('', CASES, svm.TYPES, ALL))
        for extra in ('FAIL: arm_svm_rbf_predict_f32 3 of 1350 cases read past supportVectors\n',
                      'FAIL: arm_svm_rbf_predict_f32 3 of 1350 cases read past in\n',
                      'FAIL: arm_svm_rbf_predict_f32 1 of 1350 cases give a wrong class\n',
                      'FAIL: arm_svm_linear_predict_f16 1 of 1566 cases fault outside the guards\n',
                      'FAIL: arm_svm_linear_predict_f16 1 vectors of 1, dense, intercept 2/2: faults outside the '
                      'guards, address 0x00000000, pc 0x10000000\n',
                      'FAIL: a read of guard 0 at 0x70020fe0 with guards 0x7 on is reported as 3\n',
                      'FAIL: HardFault, CFSR 0x00010000, HFSR 0x40000000\n'):
            self.assertIn('FAIL summaries', svm.control_verdict(log + extra, CASES, svm.TYPES, ALL), extra)
        # The linear kernels are the upstream ones; a float16 kernel has nothing to show in an image without it.
        linear = (('linear', 'f32'), ('linear', 'f16'))
        self.assertIn('nothing that was replaced', svm.control_verdict('', CASES, svm.TYPES, linear))
        self.assertIn('nothing that was replaced', svm.control_verdict('', CASES, ('f32',), (('sigmoid', 'f16'),)))


class SuitePatterns(unittest.TestCase):
    def test_files_are_the_generators(self):
        for kind_type, folder in suite.FOLDERS.items():
            files = suite.patterns(kind_type)
            self.assertEqual(sorted(files), sorted(p.name for p in Path(folder).iterdir()))
            for name, text in files.items():
                self.assertEqual((Path(folder) / name).read_text(), text, name)

    def test_calls(self):
        self.assertEqual({kind: len(suite.calls(kind)) for kind in svm.KINDS},
                         {'linear': 180, 'polynomial': 180, 'rbf': 150, 'sigmoid': 150})
        for kind in svm.KINDS:
            calls = suite.calls(kind)
            configs, pool, refs = suite.tables(kind)
            self.assertLessEqual(set(calls), set(CASES))
            self.assertEqual(len(configs), len(suite.ROW) * len(calls))
            self.assertEqual(len(refs), len(calls))
            self.assertTrue(all(-32768 <= v <= 32767 for v in configs))
            for n, case in enumerate(calls):
                count, dim, offset, intercept2, hot, coef, gamma, coef0, degree = configs[9 * n:9 * n + 9]
                s = svm.case_set(case)
                self.assertEqual((count, dim, intercept2, hot, coef), case[1:])
                self.assertEqual((gamma, coef0, degree), (s.gamma, s.coef0, s.degree))
                self.assertEqual(pool[offset:offset + dim + count + count * dim], s.x + s.dual + s.sv)
                self.assertEqual(refs[n], svm.CLASSES[svm.expected(case)])
            self.assertEqual(set(refs), set(svm.CLASSES))

    def test_calls_reach_every_block_of_the_helium_kernels(self):
        self.assertEqual(suite.COUNTS, tuple(range(10)))
        self.assertEqual({(n // 4, n % 4) for n in suite.COUNTS},
                         {(q, m) for q in range(3) for m in range(4) if 4 * q + m < 10})
        for lanes in svm.LANES.values():
            self.assertEqual({(d >= lanes, d % lanes) for d in suite.DIMS}, {(False, 3), (True, 0), (True, 1)})
        for kind in svm.KINDS:
            lone = Counter((c.count, c.hot) for c in suite.calls(kind) if c.hot >= 0)
            self.assertEqual(lone, {(n, p): 2 for n in suite.COUNTS for p in range(n)})
        # The upstream Helium sigmoid kernels fail the suite, at 3 and 7 support vectors only.
        wrong = [c for c in suite.calls('sigmoid') if svm.expected(c, True) != svm.expected(c)]
        self.assertEqual(Counter(c.count for c in wrong), {3: 5, 7: 4})

    def test_pattern_files(self):
        for kind_type in svm.TYPES:
            files = suite.patterns(kind_type)
            self.assertEqual(len(files), 12)
            letter, digits, real = suite.FORMATS[kind_type]
            for kind in svm.KINDS:
                configs, pool, refs = suite.tables(kind)
                lines = files[f'Inputs{suite.NAMES[kind]}1_{kind_type}.txt'].splitlines()
                self.assertEqual(lines[:2], [letter, str(len(pool))])
                values = [struct.unpack(real, int(word, 16).to_bytes(digits // 2, 'little'))[0] for word in lines[3::2]]
                self.assertEqual(values, pool)
                lines = files[f'Configs{suite.NAMES[kind]}1_s16.txt'].splitlines()
                self.assertEqual(lines[:2], ['H', str(len(configs))])
                self.assertEqual([(int(word, 16) ^ 0x8000) - 0x8000 for word in lines[3::2]], configs)
                lines = files[f'Refs{suite.NAMES[kind]}1_s32.txt'].splitlines()
                self.assertEqual(lines[:2], ['W', str(len(refs))])
                self.assertEqual([int(word, 16) for word in lines[3::2]], refs)

    def test_suite_bounds_hold_the_patterns(self):
        for kind_type, text in SUITE_CPP.items():
            for line in ('#define MAX_COUNT 9', '#define MAX_DIM 17', '#define ROW 9U',
                         'static const int32_t classes[2] = {11, 22};',
                         'const int32_t count = cfg[0], dim = cfg[1], offset = cfg[2], hot = cfg[4];',
                         '(i == hot ? cfg[5] : 0)', '(0.5f * (float32_t)cfg[3])', 'cfg[6];', 'cfg[7];',
                         'call.degree = cfg[8];', 'place(inBuf, &pool[offset], dim);',
                         'place(dualBuf, &pool[offset + dim], count);',
                         'place(svBuf, &pool[offset + dim + count], count * dim);'):
                self.assertIn(line, text, (kind_type, line))
            for kind in svm.KINDS:
                self.assertIn(f'arm_svm_{kind}_predict_{kind_type}(&S, c.in, result);', text)
        self.assertEqual((max(suite.COUNTS), max(suite.DIMS)), (9, 17))


if __name__ == '__main__':
    unittest.main()
