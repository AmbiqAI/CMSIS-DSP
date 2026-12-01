#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the control verdict of run_mve_mat_cmplx_mult_tail.py, and for the
patterns of the BinaryExactF16 suite: python3 -m unittest Testing/Regression/test_run_mve_mat_cmplx_mult_tail.py"""
from collections import Counter
import math
from pathlib import Path
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'PatternGeneration'))
import run_mve_mat_cmplx_mult_tail as tail  # noqa: E402
import BinaryExactF16 as suite  # noqa: E402

TEST_C = (HERE / 'mve_mat_cmplx_mult_tail.c').read_text()
SUITE_CPP = (HERE.parent / 'Source/Tests/BinaryExactF16.cpp').read_text()
INF, NAN = math.inf, math.nan
# What the unmodified upstream kernels measured on Corstone-300 (Arm GNU 14.3.1, -O3): cases that read past A,
# past B and that give a wrong output, of the kernel's cases.
UPSTREAM = {'f32': (779, 0, 600, 1404), 'f16': (1088, 0, 838, 1404), 'q31': (178, 0, 0, 324),
            'q15': (0, 252, 0, 324)}


def named(cases):
    return [(tail.TYPES[k], r, i, c, tail.VARIANTS[v]) for k, r, i, c, v in cases]


def f32(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def upstream_log(kinds=tail.TYPES, cases=None):
    """The summary lines the upstream kernels of the given types print in the Helium image."""
    lines = ['FAIL: arm_mat_cmplx_mult_f32 1x1x2 finite: reads past pSrcA, address 0x70067a40, pc 0x10000c28',
             'FAIL: arm_mat_cmplx_mult_f32 2x1x1 inf-odd: element 0 is 0x7fc00000, expected 0xc02c0000']
    mine = Counter(c[0] for c in named(cases or tail.plan()))
    for kind in kinds:
        past_a, past_b, wrong, _ = UPSTREAM[kind]
        name = f'arm_mat_cmplx_mult_{kind}'
        if past_a:
            lines.append(f'FAIL: {name} {past_a} of {mine[kind]} cases read past pSrcA')
        if past_b:
            lines.append(f'FAIL: {name} {past_b} of {mine[kind]} cases read past pSrcB')
        if wrong:
            lines.append(f'FAIL: {name} {wrong} of {mine[kind]} cases give a wrong output or status')
    return '\n'.join(lines) + '\n'


class Generator(unittest.TestCase):
    def test_stream_is_the_images(self):
        self.assertEqual(tail.xorshift(1), 0x00042021)
        self.assertEqual(tail.inputs('f32', 2, 1, 1), ([-6, -5, 1, 2], [3, -5]))
        self.assertEqual(tail.inputs('q15', 1, 1, 1), ([5643, 10581], [15181, 5276]))
        for text in ('*state ^= *state << 13;', '*state ^= *state >> 17;', '*state ^= *state << 5;',
                     '0x9E3779B9U ^ ((uint32_t)c->kernel << 24 | (uint32_t)c->rows << 16 | (uint32_t)c->inner << 8',
                     '(float32_t)((int32_t)(word % 15U) - 7) * 0.25f',
                     '(q31_t)((word >> 4) ^ 0x08000000U) - 0x08000000',
                     '(q15_t)((int32_t)((word >> 16) ^ 0x8000U) - 0x8000)'):
            self.assertIn(text, TEST_C)

    def test_element_ranges(self):
        words = (0, 1, 14, 15, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x12345678)
        self.assertEqual({tail.element('f32', w) for w in range(15)}, set(range(-7, 8)))
        self.assertEqual([tail.element('q31', w) for w in words],
                         [0, 0, 0, 0, 2**27 - 1, -2**27, -1, 0x1234567])
        self.assertEqual([tail.element('q15', w) for w in words], [0, 0, 0, 0, 32767, -32768, -1, 0x1234])
        self.assertEqual(tail.element('f16', 0x12345678), tail.element('f32', 0x12345678))

    def test_shapes_get_their_own_inputs(self):
        seen = set()
        for kind in tail.TYPES:
            for rows in tail.ROWS:
                for inner in tail.INNER:
                    for cols in tail.COLS:
                        a, b = tail.inputs(kind, rows, inner, cols)
                        self.assertEqual((len(a), len(b)), (2 * rows * inner, 2 * inner * cols))
                        seen.add((tuple(a), tuple(b)))
        self.assertEqual(len(seen), len(tail.TYPES) * len(tail.ROWS) * len(tail.INNER) * len(tail.COLS))


class Model(unittest.TestCase):
    def test_fixed_point_is_the_plain_c_definition(self):
        # (5643 + 10581j)(15181 + 5276j) = 29841027 + 190402629j, shifted right by 15
        self.assertEqual(tail.expected('q15', 1, 1, 1), [910, 5810])
        self.assertEqual(tail.product('q15', [-32768, -32768], [-32768, -32768], 1, 1, 1), [0, 0x7FFF])
        self.assertEqual(tail.product('q15', [-32768, 0, -32768, 0], [32767, 0, 32767, 0], 1, 2, 1), [0x8000, 0])
        self.assertEqual(tail.product('q15', [-1, 0], [1, 0], 1, 1, 1), [0xFFFF, 0])
        self.assertEqual(tail.product('q31', [-1, 0], [1, 0], 1, 1, 1), [0xFFFFFFFF, 0])
        self.assertEqual(tail.product('q31', [-2**31, 0], [-2**31, 0], 1, 1, 1), [0x7FFFFFFF, 0])
        self.assertEqual(tail.product('q31', [-2**31, 0, -2**31, 0], [2**31 - 1, 0, 2**31 - 1, 0], 1, 2, 1),
                         [0x80000000, 0])
        # Two products of 2^62 wrap the 64-bit accumulator to -2^63, as the scalar path's does.
        self.assertEqual(tail.product('q31', [-2**31, 0, -2**31, 0], [-2**31, 0, -2**31, 0], 1, 2, 1), [0x80000000, 0])

    def test_matrix_layout(self):
        # [[1, 2], [3, 4]] x [[5], [6]] in quarters, real parts only: rows of A by the column of B.
        a = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0]
        b = [5.0, 0.0, 6.0, 0.0]
        self.assertEqual(tail.product('f32', a, b, 2, 2, 1), [f32(17.0), 0, f32(39.0), 0])
        self.assertEqual(tail.product('f32', [0.0, 1.0], [0.0, 1.0], 1, 1, 1), [f32(-1.0), 0])
        self.assertEqual(tail.product('f32', [1.0, 2.0], [3.0, 4.0], 1, 1, 1), [f32(-5.0), f32(10.0)])

    def test_float_bits(self):
        self.assertEqual(tail.float_bits('f32', 1.5), 0x3FC00000)
        self.assertEqual(tail.float_bits('f16', 1.5), 0x3E00)
        self.assertEqual(tail.float_bits('f32', -0.0), 0)
        self.assertEqual(tail.float_bits('f16', NAN), 0x7E00)
        self.assertEqual(tail.float_bits('f32', -INF), 0xFF800000)
        self.assertEqual(tail.float_bits('f16', INF), 0x7C00)
        with self.assertRaises(ValueError):
            tail.float_bits('f16', 2049.0)
        with self.assertRaises(ValueError):
            tail.float_bits('f32', 0.1)

    def test_every_finite_output_is_exact_in_any_order(self):
        # Inputs of at most 7/4 in magnitude: a partial sum of 9 products is below 2 * 9 * 49/16 < 2^11 / 16,
        # so it is a multiple of 1/16 with at most 11 significant bits, exact in float16.
        self.assertLess(2 * max(tail.INNER) * 49, 2**11)
        for kind, r, i, c, v in named(tail.plan(tail.FLOAT_TYPES)):
            tail.expected(kind, r, i, c, v)

    def test_non_finite_rows(self):
        classes = Counter()
        for kind in tail.FLOAT_TYPES:
            nan, inf, sign = tail.NAN_BITS[kind], tail.INF_BITS[kind], tail.SIGN_BIT[kind]
            for rows in tail.ROWS:
                for cols in tail.COLS:
                    finite = tail.expected(kind, rows, 3, cols)
                    for variant in tail.VARIANTS[1:]:
                        poisoned = tail.poisoned_rows(rows, variant)
                        words = tail.expected(kind, rows, 3, cols, variant)
                        for row in range(rows):
                            mine = words[2 * row * cols:2 * (row + 1) * cols]
                            if row not in poisoned:
                                self.assertEqual(mine, finite[2 * row * cols:2 * (row + 1) * cols])
                                continue
                            for word in mine:
                                self.assertIn(word & ~sign, (nan, inf))
                                classes[(variant[:3], 'nan' if word == nan else 'inf+' if word == inf else 'inf-')] += 1
        # An infinity times a zero of B is NaN, otherwise an infinity of the product's sign; a NaN stays NaN.
        self.assertEqual(set(classes), {('inf', 'nan'), ('inf', 'inf+'), ('inf', 'inf-'), ('nan', 'nan')})

    def test_poisoned_rows(self):
        self.assertEqual(tail.poisoned_rows(9, 'finite'), ())
        self.assertEqual(tail.poisoned_rows(9, 'inf-odd'), (1, 3, 5, 7))
        self.assertEqual(tail.poisoned_rows(9, 'nan-even'), (2, 4, 6, 8))
        self.assertEqual(tail.poisoned_rows(2, 'nan-even'), ())
        self.assertEqual(tail.poisoned_rows(1, 'inf-odd'), ())
        a, _ = tail.float_inputs('f32', 4, 2, 1, 'inf-odd')
        self.assertEqual([n for n, v in enumerate(a) if math.isinf(v)], [4, 12])
        self.assertEqual((a[4], a[12]), (INF, -INF))
        a, _ = tail.float_inputs('f16', 5, 2, 1, 'nan-even')
        self.assertEqual([n for n, v in enumerate(a) if math.isnan(v)], [9, 17])
        for text in ('const uint32_t i = 2U * k * c->inner + (inf ? 0U : 1U);', '(k & 2U) ? 0xff800000U : 0x7f800000U',
                     '(k & 2U) ? 0xfc00U : 0x7c00U', 'for (unsigned k = 1; k < c->rows; ++k)'):
            self.assertIn(text, TEST_C)


class Plan(unittest.TestCase):
    def test_counts(self):
        cases = named(tail.plan())
        self.assertEqual(Counter(c[0] for c in cases), {k: v[3] for k, v in UPSTREAM.items()})
        self.assertEqual(len(cases), 3456)
        self.assertEqual(len(set(cases)), len(cases))
        self.assertEqual(len(tail.plan(tail.image_types('scalar', False))), 2052)
        self.assertEqual(tail.plan(tail.image_types('scalar', True)), tail.plan())
        self.assertEqual(tail.image_types('helium', False), tail.TYPES)

    def test_fixed_point_runs_finite_cases_only(self):
        for kind, r, i, c, v in named(tail.plan()):
            if kind not in tail.FLOAT_TYPES:
                self.assertEqual(v, 'finite')
            elif v != 'finite':
                self.assertTrue(tail.poisoned_rows(r, v))

    def test_every_shape_class_runs(self):
        for kind in tail.TYPES:
            shapes = {c[1:4] for c in named(tail.plan((kind,)))}
            self.assertEqual(len(shapes), 9 * 9 * 4)
            for n in (1, 2, 3, 4):
                self.assertIn((n, n, n), shapes)
            # Blocks of four rows (two for q31) with every count of remaining rows, at every remainder of a row.
            self.assertEqual({(r // 4, r % 4, i % 4) for r, i, c in shapes if not tail.is_special(r, i, c)},
                             {(q, m, n) for q in range(3) for m in range(4) for n in range(4) if 4 * q + m in tail.ROWS})
            # q15 takes two columns of B at a time.
            self.assertEqual({(c // 2, c % 2) for _, _, c in shapes}, {(0, 1), (1, 0), (1, 1), (2, 0)})

    def test_header(self):
        cases = tail.plan(('q15',))[:3]
        text = tail.header(cases)
        self.assertIn('#define TAIL_MAX_ROWS 9u\n#define TAIL_MAX_INNER 9u\n#define TAIL_MAX_COLS 4u\n', text)
        self.assertIn('#define TAIL_CASE_COUNT 3u\n', text)
        self.assertIn('    {3, 1, 1, 1, 0, 0},\n    {3, 1, 1, 2, 0, 2},\n    {3, 1, 1, 3, 0, 6},\n', text)
        self.assertIn('static const uint32_t TAIL_EXPECTED[12] = {\n    0x0000038Eu, 0x000016B2u,', text)
        self.assertIn('enum { K_F32, K_F16, K_Q31, K_Q15, KERNELS };', TEST_C)
        self.assertIn('enum { V_FINITE, V_INF_ODD, V_NAN_ODD, V_INF_EVEN, V_NAN_EVEN, VARIANTS };', TEST_C)
        self.assertIn('uint8_t kernel, rows, inner, cols, variant;', TEST_C)


class Upstream(unittest.TestCase):
    def test_which_shapes_read_past_a_matrix(self):
        reads = tail.upstream_reads_past
        # The 3x3 routines of f32 and f16 load whole vectors; q31 predicates its third element.
        self.assertEqual([reads(k, 3, 3, 3) for k in tail.TYPES], ['A', 'A', None, 'B'])
        self.assertEqual([reads(k, 2, 2, 2) for k in tail.TYPES], [None, None, None, 'B'])
        self.assertEqual([reads(k, 4, 4, 4) for k in tail.TYPES], [None, None, None, None])
        self.assertEqual([reads(k, 1, 1, 1) for k in tail.TYPES], [None, None, None, 'B'])
        self.assertEqual([reads(k, 2, 1, 1) for k in tail.TYPES], ['A', 'A', 'A', 'B'])
        self.assertEqual([reads(k, 5, 2, 3) for k in tail.TYPES], [None, 'A', None, 'B'])
        self.assertEqual([reads(k, 5, 8, 3) for k in tail.TYPES], [None, None, None, None])
        self.assertEqual([reads(k, 4, 4, 3) for k in tail.TYPES], [None, None, None, None])

    def test_leaks_need_a_non_finite_row_after_a_partial_block(self):
        self.assertTrue(tail.upstream_leaks('f32', 2, 1, 1, 'inf-odd'))
        self.assertFalse(tail.upstream_leaks('f32', 2, 1, 1, 'finite'))
        self.assertFalse(tail.upstream_leaks('f32', 2, 2, 1, 'inf-odd'))
        self.assertTrue(tail.upstream_leaks('f16', 3, 2, 1, 'nan-even'))
        self.assertFalse(tail.upstream_leaks('q31', 2, 1, 1, 'finite'))

    def test_counts_are_the_measured_ones(self):
        for kind, (past_a, past_b, wrong, total) in UPSTREAM.items():
            mine = [c for c in named(tail.plan()) if c[0] == kind]
            self.assertEqual(len(mine), total)
            self.assertEqual(len([c for c in mine if tail.upstream_reads_past(*c[:4]) == 'A']), past_a, kind)
            self.assertEqual(len([c for c in mine if tail.upstream_reads_past(*c[:4]) == 'B']), past_b, kind)
            self.assertEqual(len([c for c in mine if tail.upstream_leaks(*c)]), wrong, kind)


class Verdicts(unittest.TestCase):
    def test_pass_needs_the_line_and_no_failure(self):
        cases = tail.plan()
        line = 'PASS: 3456 complex matrix-product tail cases (helium)'
        self.assertEqual(tail.pass_line(cases, 'helium'), line)
        self.assertTrue(tail.passed(line + '\n', 0, cases, 'helium'))
        self.assertFalse(tail.passed(line + '\n', 1, cases, 'helium'))
        self.assertFalse(tail.passed(line + '\nFAIL: x\n', 0, cases, 'helium'))
        self.assertFalse(tail.passed(line.replace('3456', '3455') + '\n', 0, cases, 'helium'))
        self.assertFalse(tail.passed(line + '\n', 0, cases, 'scalar'))
        self.assertFalse(tail.passed('', 0, cases, 'helium'))
        self.assertIn('printf("PASS: %u complex matrix-product tail cases (%s)\\n", passed, TAIL_IMAGE);', TEST_C)

    def test_control_accepts_the_upstream_defect(self):
        cases = tail.plan()
        self.assertIsNone(tail.control_verdict(upstream_log(), cases, tail.TYPES))
        self.assertIsNone(tail.control_verdict(upstream_log(('f16',)), cases, ['f16']))
        self.assertIsNone(tail.control_verdict(upstream_log(('q15', 'q31')), cases, ['q31', 'q15']))
        for text in ('FAIL: %s %u of %u cases read past pSrc%c\\n', 'FAIL: %s %u of %u cases give a wrong output or status\\n',
                     'FAIL: %s %ux%ux%u %s: reads past pSrc%c, address 0x%08lx, pc 0x%08lx\\n',
                     'FAIL: %s %ux%ux%u %s: element %lu is 0x%lx, expected 0x%lx\\n'):
            self.assertIn(text, TEST_C)

    def test_control_rejects_anything_else(self):
        cases = tail.plan()
        log = upstream_log()
        self.assertIn('reported PASS', tail.control_verdict(log + 'PASS: 3456 complex matrix-product tail cases (helium)\n',
                                                            cases, tail.TYPES))
        self.assertIn('FAIL summaries', tail.control_verdict(log.replace('779 of', '778 of'), cases, tail.TYPES))
        self.assertIn('FAIL summaries', tail.control_verdict(upstream_log(('f32', 'f16', 'q31')), cases, tail.TYPES))
        self.assertIn('FAIL summaries', tail.control_verdict(log, cases, ['f32']))
        self.assertIn('FAIL summaries', tail.control_verdict('', cases, tail.TYPES))
        extra = log + 'FAIL: arm_mat_cmplx_mult_f32 1 of 1404 cases fault outside the guards\n'
        self.assertIn('FAIL summaries', tail.control_verdict(extra, cases, tail.TYPES))
        unguarded = log + 'FAIL: a read of guard 0 at 0x70067a40 is not reported as its fault\n'
        self.assertIn('FAIL summaries', tail.control_verdict(unguarded, cases, tail.TYPES))
        # The Arm GNU scalar image has no f16 kernel to replace.
        self.assertIn('none of the replaced', tail.control_verdict('', tail.plan(('f32', 'q31', 'q15')), ['f16']))


class SuitePatterns(unittest.TestCase):
    def test_files_are_the_generators(self):
        files = suite.patterns()
        self.assertEqual(sorted(files), sorted(p.name for p in Path(suite.FOLDER).iterdir()))
        for name, text in files.items():
            self.assertEqual((Path(suite.FOLDER) / name).read_text(), text, name)

    def test_calls(self):
        calls = suite.calls()
        configs, a_pool, b_pool, refs = suite.tables()
        self.assertEqual(len(configs), 5 * len(calls))
        self.assertEqual(len(calls), 438)
        self.assertEqual(Counter(v for _, _, _, v in calls), {'finite': 164, 'inf-odd': 146, 'nan-even': 128})
        self.assertEqual(len(refs), sum(2 * r * c for r, _, c, _ in calls))
        self.assertEqual(len(a_pool), sum(2 * r * i for r, i, _, _ in calls))
        self.assertEqual(len(b_pool), sum(2 * i * c for r, i, c in suite.SHAPES))
        position = 0
        for n, (r, i, c, v) in enumerate(calls):
            rows, inner, cols, a_offset, b_offset = configs[5 * n:5 * n + 5]
            self.assertEqual((rows, inner, cols), (r, i, c))
            a = a_pool[a_offset:a_offset + 2 * r * i]
            b = b_pool[b_offset:b_offset + 2 * i * c]
            self.assertEqual(len(a), 2 * r * i)
            self.assertEqual(len(b), 2 * i * c)
            values = [[struct.unpack('<e', struct.pack('<H', w))[0] for w in m] for m in (a, b)]
            self.assertEqual(tail.product('f16', values[0], values[1], r, i, c), refs[position:position + 2 * r * c])
            position += 2 * r * c
        self.assertEqual(position, len(refs))

    def test_shapes_reach_every_path_of_the_helium_kernel(self):
        shapes = set(suite.SHAPES)
        self.assertEqual(len(shapes), len(suite.SHAPES))
        for n in (1, 2, 3, 4):
            self.assertIn((n, n, n), shapes)
        general = {(r // 4, r % 4, i % 4) for r, i, c in shapes if not tail.is_special(r, i, c)}
        self.assertEqual(general, {(q, m, n) for q in range(3) for m in range(4) for n in range(4) if 0 < 4 * q + m < 10})
        self.assertLessEqual({v for _, _, _, v in suite.calls()}, set(tail.VARIANTS))
        # Each row but the first starts with a non-finite element in one of the variants.
        self.assertEqual(sorted(tail.poisoned_rows(9, 'inf-odd') + tail.poisoned_rows(9, 'nan-even')), list(range(1, 9)))

    def test_suite_bounds_hold_the_patterns(self):
        for text in ('#define MAX_ROWS 9U', '#define MAX_INNER 9U', '#define MAX_COLS 4U',
                     'const unsigned long nbRows = configs.nbSamples() / 5;',
                     'status = arm_mat_cmplx_mult_f16(&ma, &mb, &md);'):
            self.assertIn(text, SUITE_CPP)
        self.assertEqual((max(r for r, _, _ in suite.SHAPES), max(i for _, i, _ in suite.SHAPES),
                          max(c for _, _, c in suite.SHAPES)), (9, 9, 4))


if __name__ == '__main__':
    unittest.main()
