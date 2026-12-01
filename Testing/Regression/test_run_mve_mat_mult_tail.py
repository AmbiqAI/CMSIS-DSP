#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the control verdict of run_mve_mat_mult_tail.py:
python3 -m unittest Testing/Regression/test_run_mve_mat_mult_tail.py"""
from collections import Counter
from pathlib import Path
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_mve_mat_mult_tail as tail  # noqa: E402

TEST_C = (HERE / 'mve_mat_mult_tail.c').read_text()
ALL = tail.TYPES + ('helium_utils',)
# What the unmodified upstream kernels and arm_helium_utils.h measured on Corstone-300 (Arm GNU 14.3.1 and
# ATfE 20.1.0, -O2 and -O3): cases that read past A, past B and past the scratch buffer, of the kernel's cases.
UPSTREAM = {'q31': (389, 0, 0, 510), 'opt_q31': (389, 377, 387, 510), 'q15': (449, 426, 446, 510),
            'q7': (480, 0, 477, 510), 'trans_q31': (0, 63, 0, 85), 'trans_q15': (0, 71, 0, 85),
            'cmplx_trans_q31': (0, 45, 0, 85), 'cmplx_trans_q15': (0, 65, 0, 85),
            'cmplx_trans_f32': (0, 45, 0, 85), 'cmplx_trans_f16': (0, 65, 0, 85)}
SCALAR_GNU = tuple(t for t in tail.TYPES if t != 'cmplx_trans_f16')


def named(cases):
    return [(tail.TYPES[k], r, i, c) for k, r, i, c in cases]


def upstream_log(replaced=ALL, kinds=tail.TYPES):
    """The lines the Helium image prints with the given upstream files."""
    lines = ['FAIL: arm_mat_mult_q31 1x1x2: reads past pSrcA, address 0x70020fc0, pc 0x10000b66',
             'FAIL: arm_mat_trans_q31 1x1x1: reads past pSrc, address 0x70021360, pc 0x10002212']
    for kind, (past_a, past_b, past_s, total) in UPSTREAM.items():
        if kind not in kinds:
            continue
        own = kind in replaced
        for count, matrix, mine in zip((past_a, past_b, past_s), tail.MATRICES[kind],
                                       (own, 'helium_utils' in replaced, own)):
            if count and mine:
                lines.append(f'FAIL: {tail.NAME[kind]} {count} of {total} cases read past {matrix}')
    return '\n'.join(lines) + '\n'


class Generator(unittest.TestCase):
    def test_stream_is_the_images(self):
        self.assertEqual(tail.xorshift(1), 0x00042021)
        self.assertEqual(tail.inputs('q31', 1, 1, 1), ([122729808], [-22654896]))
        self.assertEqual(tail.inputs('q7', 2, 2, 2), ([122, 55, 22, 2], [-67, 43, -123, 16]))
        self.assertEqual(tail.inputs('trans_q15', 1, 2, 1)[0], [])
        for text in ('*state ^= *state << 13;', '*state ^= *state >> 17;', '*state ^= *state << 5;',
                     '0x9E3779B9U ^ ((uint32_t)c->kernel << 24 | (uint32_t)c->rows << 16 | (uint32_t)c->inner << 8',
                     '((q31_t)((word >> 8) ^ 0x800000U) - 0x800000) * 16',
                     '(q15_t)((int32_t)((word >> 16) ^ 0x8000U) - 0x8000)', 'p[i] = (uint8_t)(word >> 24);',
                     '0x3F000000U | (word & 0x807FFFFFU)', '(uint16_t)(0x3800U | ((word >> 16) & 0x83FFU))',
                     'K_Q31, K_OPT_Q31, K_Q15, K_Q7, K_TRANS_Q31, K_TRANS_Q15,\n'
                     '    K_CMPLX_TRANS_Q31, K_CMPLX_TRANS_Q15, K_CMPLX_TRANS_F32, K_CMPLX_TRANS_F16, KERNELS',
                     'uint8_t kernel, rows, inner, cols;'):
            self.assertIn(text, TEST_C)

    def test_element_ranges(self):
        words = (0, 0xFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x12345678)
        self.assertEqual([tail.element('q31', w) for w in words],
                         [0, 0, (2**23 - 1) * 16, -2**27, -16, 0x123456 * 16])
        self.assertEqual(tail.element('opt_q31', 0x12345678), tail.element('trans_q31', 0x12345678))
        self.assertEqual([tail.element('q15', w) for w in words], [0, 0, 32767, -32768, -1, 0x1234])
        self.assertEqual([tail.element('q7', w) for w in words], [0, 0, 127, -128, -1, 0x12])
        self.assertEqual(tail.element('cmplx_trans_q31', 0x12345678), tail.element('q31', 0x12345678))
        self.assertEqual(tail.element('cmplx_trans_q15', 0x12345678), tail.element('q15', 0x12345678))

    def test_floats_are_finite_and_of_both_signs(self):
        words = (0, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x12345678)
        bits = [tail.element('cmplx_trans_f32', w) for w in words]
        self.assertEqual(bits, [0x3F000000, 0x3F7FFFFF, 0xBF000000, 0xBF7FFFFF, 0x3F345678])
        self.assertEqual([struct.unpack('<f', struct.pack('<I', b))[0] for b in bits[:3]], [0.5, 1 - 2**-24, -0.5])
        bits = [tail.element('cmplx_trans_f16', w) for w in words]
        self.assertEqual(bits, [0x3800, 0x3BFF, 0xB800, 0xBBFF, 0x3A34])
        self.assertEqual([struct.unpack('<e', struct.pack('<H', b))[0] for b in bits[:3]], [0.5, 1 - 2**-11, -0.5])

    def test_no_32_bit_sum_wraps_and_every_product_is_a_multiple_of_256(self):
        # so the upstream q31 kernels, which add the products shifted right by 8 with rounding, are exact
        largest = max(abs(tail.element('q31', w)) for w in (0x7FFFFFFF, 0x80000000))
        self.assertLess(max(tail.INNER) * largest**2, 2**62)
        self.assertEqual({tail.element('q31', w) % 16 for w in range(0, 2**16, 257)}, {0})

    def test_shapes_get_their_own_inputs(self):
        seen = set()
        for kind, rows, inner, cols in named(tail.plan()):
            a, b = tail.inputs(kind, rows, inner, cols)
            width = 2 if kind in tail.CMPLX_TRANSPOSES else 1
            self.assertEqual((len(a), len(b)), (rows * inner if kind in tail.PRODUCTS else 0, width * inner * cols))
            seen.add((tuple(a), tuple(b)))
        self.assertEqual(len(seen), len(tail.plan()))


class Model(unittest.TestCase):
    def test_products_are_the_plain_c_definition(self):
        self.assertEqual(tail.product('q31', [2**30], [2**30], 1, 1, 1), [2**29])
        self.assertEqual(tail.product('q31', [-1], [1], 1, 1, 1), [-1])
        # The q31 result is truncated, not saturated, and the 64-bit accumulator wraps.
        self.assertEqual(tail.product('q31', [-2**31], [-2**31], 1, 1, 1), [-2**31])
        self.assertEqual(tail.product('q31', [-2**31, -2**31], [-2**31, -2**31], 1, 2, 1), [0])
        self.assertEqual(tail.product('q15', [-32768], [-32768], 1, 1, 1), [32767])
        self.assertEqual(tail.product('q15', [-32768, -32768], [32767, 32767], 1, 2, 1), [-32768])
        self.assertEqual(tail.product('q15', [-1], [1], 1, 1, 1), [-1])
        self.assertEqual(tail.product('q7', [-128], [-128], 1, 1, 1), [127])
        self.assertEqual(tail.product('q7', [-128, -128], [127, 127], 1, 2, 1), [-128])
        self.assertEqual(tail.product('q7', [-1], [1], 1, 1, 1), [-1])

    def test_matrix_layout(self):
        # [[1, 2], [3, 4]] x [[5, 6], [7, 8]] = [[19, 22], [43, 50]], in units of 2^7
        a, b = [128, 256, 384, 512], [5, 6, 7, 8]
        self.assertEqual(tail.product('q15', [v * 256 for v in a], b, 2, 2, 2), [19, 22, 43, 50])
        self.assertEqual(tail.product('q15', [v * 256 for v in a[:2]], b, 1, 2, 2), [19, 22])
        self.assertEqual(tail.transpose([1, 2, 3, 4, 5, 6], 3, 2), [1, 3, 5, 2, 4, 6])
        self.assertEqual(tail.transpose([1, 2, 3, 4, 5, 6], 2, 3), [1, 4, 2, 5, 3, 6])
        # [[1+2j, 3+4j, 5+6j]] to a column, and [[1+2j, 3+4j], [5+6j, 7+8j]]
        self.assertEqual(tail.transpose([1, 2, 3, 4, 5, 6], 1, 3, 2), [1, 2, 3, 4, 5, 6])
        self.assertEqual(tail.transpose([1, 2, 3, 4, 5, 6, 7, 8], 2, 2, 2), [1, 2, 5, 6, 3, 4, 7, 8])

    def test_expected_words(self):
        self.assertEqual(tail.expected('q15', 2, 3, 2), [9469, 60217, 20695, 23814])
        a, b = tail.inputs('q31', 1, 1, 1)
        self.assertEqual(tail.expected('q31', 1, 1, 1), [((a[0] * b[0]) >> 31) & 0xFFFFFFFF])
        b = tail.inputs('trans_q15', 1, 3, 2)[1]
        self.assertEqual(tail.expected('trans_q15', 1, 3, 2), [v & 0xFFFF for v in b[0::2] + b[1::2]])
        b = tail.inputs('cmplx_trans_f16', 1, 2, 2)[1]
        self.assertEqual(tail.expected('cmplx_trans_f16', 1, 2, 2), b[0:2] + b[4:6] + b[2:4] + b[6:8])
        for kind, rows, inner, cols in named(tail.plan()):
            words = tail.expected(kind, rows, inner, cols)
            width = 2 if kind in tail.CMPLX_TRANSPOSES else 1
            self.assertEqual(len(words), rows * cols if kind in tail.PRODUCTS else width * inner * cols)
            self.assertTrue(all(0 <= w < 2**tail.BITS[kind] for w in words))

    def test_q15_and_q7_cases_saturate(self):
        for kind, low, high in (('q15', 0x8000, 0x7FFF), ('q7', 0x80, 0x7F)):
            words = [w for k, r, i, c in named(tail.plan()) if k == kind for w in tail.expected(k, r, i, c)]
            self.assertIn(low, words)
            self.assertIn(high, words)


class Plan(unittest.TestCase):
    def test_counts(self):
        cases = named(tail.plan())
        self.assertEqual(Counter(c[0] for c in cases), {k: v[3] for k, v in UPSTREAM.items()})
        self.assertEqual(len(cases), 2550)
        self.assertEqual(len(set(cases)), len(cases))
        # Arm GNU's scalar image has no float16 kernel.
        self.assertEqual(tail.image_types('helium', False), tail.TYPES)
        self.assertEqual(tail.image_types('scalar', True), tail.TYPES)
        self.assertEqual(tail.image_types('scalar', False), SCALAR_GNU)
        self.assertEqual(len(tail.plan(SCALAR_GNU)), 2465)
        self.assertEqual(tail.plan(SCALAR_GNU), [c for c in tail.plan() if tail.TYPES[c[0]] != 'cmplx_trans_f16'])

    def test_every_shape_class_runs(self):
        for kind in tail.PRODUCTS:
            shapes = {c[1:] for c in named(tail.plan()) if c[0] == kind}
            for n in (1, 2, 3, 4):
                self.assertIn((n, n, n), shapes)
                self.assertEqual(tail.is_special(kind, n, n, n), kind != 'q7' or n > 1)
            # One row, one column, pairs of rows and of columns with and without a last one (q31: blocks of four
            # rows with every count of remaining rows), each at every remainder of a row and with a whole vector.
            for rows in tail.ROWS:
                for cols in tail.COLS:
                    inner = {i for r, i, c in shapes if (r, c) == (rows, cols)}
                    self.assertEqual({i % tail.LANES[kind] for i in inner}, set(range(tail.LANES[kind])))
                    self.assertTrue({i // tail.LANES[kind] for i in inner} >= {0, 1})
            self.assertEqual({(r // 4, r % 4) for r in tail.ROWS}, {(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (2, 0)})
            self.assertEqual({(c // 2, c % 2) for c in tail.COLS}, {(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)})
        for kind in tail.TRANSPOSES:
            shapes = {c[1:] for c in named(tail.plan()) if c[0] == kind}
            self.assertEqual(shapes, {(1, i, c) for i in tail.INNER for c in tail.COLS})

    def test_header(self):
        cases = [c for c in tail.plan() if tail.TYPES[c[0]] == 'q15'][:3] + [tail.plan(SCALAR_GNU)[-1]]
        text = tail.header(cases)
        self.assertIn('#define TAIL_MAX_ROWS 8u\n#define TAIL_MAX_INNER 17u\n#define TAIL_MAX_COLS 5u\n', text)
        self.assertIn('#define TAIL_CASE_COUNT 4u\n', text)
        self.assertIn('    {2, 1, 1, 1, 0},\n    {2, 1, 1, 2, 1},\n    {2, 1, 1, 3, 3},\n    {8, 1, 17, 5, 6},\n', text)
        self.assertIn(f'static const uint32_t TAIL_EXPECTED[{6 + 2 * 17 * 5}] = {{\n    0x', text)


class Upstream(unittest.TestCase):
    def reads(self, rows, inner, cols, replaced=ALL):
        return [''.join(sorted(tail.upstream_reads_past(k, rows, inner, cols, replaced))) for k in tail.PRODUCTS]

    def test_square_routines(self):
        # A whole vector per row: four values for q31 (in bounds from 4x4), eight for q15, sixteen for q7.
        self.assertEqual(self.reads(1, 1, 1), ['', '', '', 'AS'])
        self.assertEqual(self.reads(2, 2, 2), ['A', 'A', 'A', 'A'])
        self.assertEqual(self.reads(3, 3, 3), ['A', 'A', 'A', 'A'])
        self.assertEqual(self.reads(4, 4, 4), ['', '', 'A', 'A'])

    def test_general_path(self):
        # A row that is whole vectors: nothing, and the 32-bit and 16-bit transposes of four and eight rows too.
        self.assertEqual(self.reads(5, 16, 3), ['', '', '', ''])
        self.assertEqual(self.reads(5, 8, 3), ['', '', '', 'AS'])
        self.assertEqual(self.reads(5, 4, 3), ['', '', 'ABS', 'AS'])
        # A partial block: the last row of A, the last row of the transpose, and B through the transpose.
        self.assertEqual(self.reads(1, 1, 2), ['A', 'ABS', 'ABS', 'AS'])
        self.assertEqual(self.reads(5, 7, 3), ['A', 'ABS', 'ABS', 'AS'])
        self.assertEqual(self.reads(8, 17, 5), ['A', 'ABS', 'ABS', 'AS'])
        # A non-square product with a square B of 2x2 to 4x4 takes the transposes' own routines.
        self.assertEqual(self.reads(5, 3, 3), ['A', 'AS', 'AS', 'AS'])

    def test_first_vector_of_a_row_pair(self):
        # The row-pair loop loads the first vector of its upper row before it knows the row is that long: with
        # an inner of a whole vector nothing else is out of bounds, and it is not either (the pair has two rows).
        for kind, lanes in (('opt_q31', 4), ('q15', 8), ('q7', 16)):
            loads = tail._row_pair_loads(lanes, 2, lanes, 2)
            self.assertEqual(loads[0], ('A', 0))
            self.assertIn(('A', lanes), loads)
            self.assertEqual(tail.upstream_reads_past(kind, 2, lanes, 2, (kind,)), set())
            # Two rows of one element are shorter than the vector.
            self.assertEqual(tail.upstream_reads_past(kind, 2, 1, 2, (kind,)), {'A', 'S'})

    def test_loads_of_a_small_shape(self):
        # 3x5x3 with four lanes: one row pair by one column pair, the last column for two rows, the last row.
        loads = tail._row_pair_loads(4, 3, 5, 3)
        self.assertEqual(loads[:8], [('A', 0), ('S', 0), ('A', 5), ('S', 5), ('A', 4), ('S', 4), ('A', 9), ('S', 9)])
        self.assertEqual(loads[8:16], [('A', 0), ('S', 10), ('A', 4), ('S', 14), ('A', 5), ('S', 10), ('A', 9),
                                       ('S', 14)])
        self.assertEqual(loads[16:], [(m, s) for j in range(3) for m, s in (('A', 10), ('S', 5 * j), ('A', 14),
                                                                            ('S', 5 * j + 4))])

    def test_each_replaced_file_has_its_own_reads(self):
        self.assertEqual(self.reads(5, 7, 3, ('helium_utils',)), ['', 'B', 'B', ''])
        self.assertEqual(self.reads(5, 7, 3, ('q15',)), ['', '', 'AS', ''])
        self.assertEqual(self.reads(5, 7, 3, tail.PRODUCTS), ['A', 'AS', 'AS', 'AS'])
        self.assertEqual(self.reads(3, 3, 3, ('helium_utils',)), ['', '', '', ''])
        past = tail.upstream_reads_past
        self.assertEqual(past('trans_q31', 1, 1, 1), {'B'})
        self.assertEqual(past('trans_q15', 1, 1, 1), set())
        self.assertEqual([past('trans_q31', 1, n, n) for n in (2, 3, 4)], [set()] * 3)
        self.assertEqual(past('trans_q31', 1, 4, 5), set())
        self.assertEqual(past('trans_q31', 1, 5, 4), {'B'})
        self.assertEqual(past('trans_q15', 1, 8, 5), set())
        self.assertEqual(past('trans_q15', 1, 9, 5), {'B'})
        self.assertEqual(past('trans_q15', 1, 9, 5, tail.PRODUCTS), set())

    def test_complex_transposes(self):
        # Two rows at a time for the 32-bit types and four for the 16-bit ones, at any number of columns;
        # there are no square routines.
        past = tail.upstream_reads_past
        for kind, rows_per_vector in (('cmplx_trans_q31', 2), ('cmplx_trans_f32', 2), ('cmplx_trans_q15', 4),
                                      ('cmplx_trans_f16', 4)):
            for inner in tail.INNER:
                for cols in tail.COLS:
                    self.assertEqual(past(kind, 1, inner, cols), {'B'} if inner % rows_per_vector else set(),
                                     (kind, inner, cols))
                    self.assertEqual(past(kind, 1, inner, cols, tail.PRODUCTS), set())

    def test_counts_are_the_measured_ones(self):
        for kind, (past_a, past_b, past_s, total) in UPSTREAM.items():
            mine = [c[1:] for c in named(tail.plan()) if c[0] == kind]
            self.assertEqual(len(mine), total)
            for letter, count in zip('ABS', (past_a, past_b, past_s)):
                self.assertEqual(len([c for c in mine if letter in tail.upstream_reads_past(kind, *c)]), count,
                                 (kind, letter))


class Verdicts(unittest.TestCase):
    def test_pass_needs_the_line_and_no_failure(self):
        cases = tail.plan()
        line = 'PASS: 2550 matrix-product tail cases (helium)'
        self.assertEqual(tail.pass_line(cases, 'helium'), line)
        self.assertTrue(tail.passed(line + '\n', 0, cases, 'helium'))
        self.assertFalse(tail.passed(line + '\n', 1, cases, 'helium'))
        self.assertFalse(tail.passed(line + '\nFAIL: x\n', 0, cases, 'helium'))
        self.assertFalse(tail.passed(line.replace('2550', '2549') + '\n', 0, cases, 'helium'))
        self.assertFalse(tail.passed(line + '\n', 0, cases, 'scalar'))
        self.assertFalse(tail.passed('', 0, cases, 'helium'))
        self.assertIn('printf("PASS: %u matrix-product tail cases (%s)\\n", passed, TAIL_IMAGE);', TEST_C)

    def test_control_accepts_the_upstream_defect(self):
        cases = tail.plan()
        self.assertIsNone(tail.control_verdict(upstream_log(), cases, ALL))
        self.assertIsNone(tail.control_verdict(upstream_log(('q7',)), cases, ('q7',)))
        self.assertIsNone(tail.control_verdict(upstream_log(('helium_utils',)), cases, ('helium_utils',)))
        self.assertIsNone(tail.control_verdict(upstream_log(tail.PRODUCTS), cases, tail.PRODUCTS))
        for text in ('FAIL: %s %u of %u cases read past %s\\n', 'FAIL: %s %u of %u cases give a wrong output or status\\n',
                     'FAIL: %s %ux%ux%u: reads past %s, address 0x%08lx, pc 0x%08lx\\n',
                     'FAIL: %s %ux%ux%u: element %lu is 0x%lx, expected 0x%lx\\n',
                     '{"pSrcA", "pSrcB", "pState"}', '{"", "pSrc", "pDst"}'):
            self.assertIn(text, TEST_C)
        # The Arm GNU scalar image's cases, should a control ever judge them.
        self.assertIsNone(tail.control_verdict(upstream_log(kinds=SCALAR_GNU), tail.plan(SCALAR_GNU), ALL))
        self.assertIn('FAIL summaries', tail.control_verdict(upstream_log(), tail.plan(SCALAR_GNU), ALL))
        self.assertEqual(sorted(tail.NAME.values()), sorted(
            n.strip().strip('"') for n in TEST_C.split('KERNEL_NAME[KERNELS] = {')[1].split('}')[0].split(',')))

    def test_control_rejects_anything_else(self):
        cases = tail.plan()
        log = upstream_log()
        self.assertIn('reported PASS', tail.control_verdict(log + 'PASS: 2550 matrix-product tail cases (helium)\n',
                                                            cases, ALL))
        self.assertIn('FAIL summaries', tail.control_verdict(log.replace('389 of', '388 of'), cases, ALL))
        self.assertIn('FAIL summaries', tail.control_verdict(upstream_log(tail.PRODUCTS), cases, ALL))
        self.assertIn('FAIL summaries', tail.control_verdict(log, cases, ('q15',)))
        self.assertIn('FAIL summaries', tail.control_verdict('', cases, ALL))
        wrong = log + 'FAIL: arm_mat_mult_q31 3 of 510 cases give a wrong output or status\n'
        self.assertIn('FAIL summaries', tail.control_verdict(wrong, cases, ALL))
        extra = log + 'FAIL: arm_mat_mult_q7 1 of 510 cases fault outside the guards\n'
        self.assertIn('FAIL summaries', tail.control_verdict(extra, cases, ALL))
        unguarded = log + 'FAIL: a read of guard 0 at 0x70020fc0 with guards 0x7 on is reported as 3\n'
        self.assertIn('FAIL summaries', tail.control_verdict(unguarded, cases, ALL))
        self.assertIn('nothing that was replaced', tail.control_verdict('', cases, ()))


if __name__ == '__main__':
    unittest.main()
