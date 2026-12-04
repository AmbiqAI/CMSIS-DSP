#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model, the case plan and the control verdict of run_mve_rfft_input_bound.py:
python3 -m unittest Testing/Regression/test_run_mve_rfft_input_bound.py"""
from collections import Counter
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_mve_rfft_input_bound as bound  # noqa: E402

TEST_C = (HERE / 'mve_rfft_input_bound.c').read_text()
NAMES = [name for name, _, _ in bound.FUNCTIONS]
TABLES = {kind: bound.master_tables(kind) for kind in bound.TYPES}
# What the unmodified upstream kernels measured on Corstone-300 (Arm GNU 14.3.1 and ATfE 20.1.0, -O2 and -O3):
# cases that touch two elements past pSrc, of the function's cases in the Helium image.
UPSTREAM = {'arm_rfft_q31': (18, 36), 'arm_rfft_q15': (18, 36), 'arm_split_rfft_q31': (18, 18),
            'arm_split_rifft_q31': (0, 18), 'arm_split_rfft_q15': (18, 18), 'arm_split_rifft_q15': (0, 18)}
# Inverse split-stage cases in which the upstream kernels negate a saturated -1: every length from 128 on.
UPSTREAM_WRONG = 14


def upstream_log(replaced=bound.TYPES):
    """The lines the Helium image prints with the given upstream kernels."""
    lines = []
    for name, (past, total) in UPSTREAM.items():
        if past and name[-3:] in replaced:
            lines.append(f'FAIL: {name} fftLen=32 forward sized: touches 2 elements past pSrc (0 written), address '
                         '0x700380fc, pc 0x10000b66')
            lines.append(f'FAIL: {name} {past} of {total} cases touch up to 2 elements past pSrc (0 written)')
        if name.startswith('arm_split_rifft') and name[-3:] in replaced:
            lines.append(f'FAIL: {name} fftLen=128 inverse sized: pDst is wrong (element 51 is 0xc001, expected '
                         '0x4001)')
            lines.append(f'FAIL: {name} {UPSTREAM_WRONG} of {total} cases give a wrong output')
    return '\n'.join(lines) + '\n'


class Generator(unittest.TestCase):
    def test_stream_is_the_images(self):
        self.assertEqual(bound.xorshift(1), 0x00042021)
        self.assertEqual(bound.inputs(0, 32, 0)[:3], [-389799619, -258773300, 873647433])
        self.assertEqual(bound.inputs(1, 32, 1)[:3], [-3432, -7129, 24865])
        for text in ('*state ^= *state << 13;', '*state ^= *state >> 17;', '*state ^= *state << 5;',
                     '0x9E3779B9U ^ ((uint32_t)c->function << 24 | (uint32_t)c->inverse << 20 | c->n)',
                     'c->inverse ? (q31_t)(word ^ 0x80000000U) : (q31_t)(word >> 1) - 0x40000000',
                     '(q15_t)((int32_t)(word >> 16) - 0x8000)',
                     'enum { F_RFFT_Q31, F_RFFT_Q15, F_SPLIT_RFFT_Q31, F_SPLIT_RIFFT_Q31, F_SPLIT_RFFT_Q15, '
                     'F_SPLIT_RIFFT_Q15, FUNCTIONS };',
                     'uint8_t function, inverse, generic;\n    uint16_t n; '):
            self.assertIn(text, TEST_C)
        names = TEST_C.split('FUNCTION_NAME[FUNCTIONS] = {')[1].split('}')[0]
        self.assertEqual(re.findall(r'"(\w+)"', names), NAMES)

    def test_element_ranges(self):
        words = (0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x12345678)
        self.assertEqual([bound.element('q31', w, 0) for w in words],
                         [-2**30, -2**30, -1, 0, 2**30 - 1, (0x12345678 >> 1) - 2**30])
        self.assertEqual([bound.element('q31', w, 1) for w in words],
                         [-2**31, 1 - 2**31, -1, 0, 2**31 - 1, 0x12345678 - 2**31])
        for inverse in (0, 1):
            self.assertEqual([bound.element('q15', w, inverse) for w in words],
                             [-32768, -32768, -1, 0, 32767, 0x1234 - 32768])

    def test_inputs_have_the_documented_lengths(self):
        for f, n, inverse, generic in bound.plan():
            self.assertEqual(len(bound.inputs(f, n, inverse)), n + 2 if inverse else n)
        self.assertEqual([bound.input_length(64, i) for i in (0, 1)], [64, 66])
        self.assertEqual([bound.output_length(64, i, 'helium') for i in (0, 1)], [66, 64])
        self.assertEqual([bound.output_length(64, i, 'scalar') for i in (0, 1)], [128, 64])
        for text in ('return c->inverse ? c->n + 2U : c->n;', 'return HELIUM_IMAGE ? c->n + 2U : 2U * c->n;'):
            self.assertIn(text, TEST_C)

    def test_cases_get_their_own_inputs_whatever_the_initializer(self):
        seen = {}
        for f, n, inverse, generic in bound.plan():
            seen.setdefault((f, n, inverse), set()).add(tuple(bound.inputs(f, n, inverse)))
        self.assertTrue(all(len(v) == 1 for v in seen.values()))
        self.assertEqual(len({next(iter(v)) for v in seen.values()}), len(seen))


class Tables(unittest.TestCase):
    def test_master_tables(self):
        for kind, one in (('q31', 2**30), ('q15', 2**14)):
            a, b = TABLES[kind]
            self.assertEqual((len(a), len(b)), (8192, 8192))
            # A[0] = (1 - j) / 2 and B[0] = (1 + j) / 2
            self.assertEqual((a[0], a[1], b[0], b[1]), (one, -one, one, one))
            self.assertTrue(all(-2 * one <= v < 2 * one for v in a + b))
            self.assertTrue(min(a) < 0 < max(a))

    def test_a_length_takes_every_nth_pair(self):
        # The compact tables of a length are that subset (Scripts/genFixedRFFTTwiddleCoefs.py), so the sized and
        # the generic initializer give one expected output.
        a = TABLES['q31'][0]
        self.assertEqual(bound._pair(a, 3 * (8192 // 32)), (a[1536], a[1537]))
        text = bound.header(bound.plan((2,)), TABLES)
        rows = re.findall(r'\{2, 0, (\d), (\d+), (\d+)\},', text)
        self.assertEqual(len(rows), 18)
        self.assertEqual([r[2] for r in rows[0::2]], [r[2] for r in rows[1::2]])


class Model(unittest.TestCase):
    def test_complex_products_are_doubled_high_halves(self):
        half = 2**30
        # (0.5 + 0.5j)(0.5 - 0.5j) = 0.5, and (0.5 + 0.5j) x conj(0.5 - 0.5j) = 0.5j
        self.assertEqual(bound.cmplx_mult((half, half), (half, -half), 32), (half, 0))
        self.assertEqual(bound.cmplx_mult_conj((half, half), (half, -half), 32), (0, half))
        self.assertEqual(bound.cmplx_mult((16384, 0), (0, 16384), 16), (0, 8192))
        self.assertEqual(bound.cmplx_mult_conj((0, 16384), (16384, 0), 16), (0, 8192))
        # No rounding: the high half of a negative product is its floor.
        self.assertEqual(bound.cmplx_mult((-1, 0), (1, 0), 32), (-1, 0))
        self.assertEqual(bound.cmplx_mult_conj((1, 0), (0, 1), 16), (0, -1))
        # Both products at the limit saturate; one alone does not.
        low = -2**31
        self.assertEqual(bound.cmplx_mult_conj((low, low), (low, low), 32), (2**31 - 1, 0))
        self.assertEqual(bound.cmplx_mult((low, 0), (low, 0), 32), (2**31 - 1, 0))
        self.assertEqual(bound.cmplx_mult((-32768, 0), (-32768, 0), 16), (32767, 0))
        self.assertEqual(bound.cmplx_mult((low, low), (low, 2**31 - 1), 32), (2**31 - 1, 1))

    def test_forward_stage(self):
        a, b = TABLES['q31']
        x = bound.inputs(2, 32, 0)
        out = bound.split_forward(x, a, b, 32)
        self.assertEqual(len(out), 34)
        # The first and the last bin are the halved sum and difference of x[0]'s parts, and are real.
        self.assertEqual(out[:2], [(x[0] + x[1]) >> 1, 0])
        self.assertEqual(out[32:], [(x[0] - x[1]) >> 1, 0])
        # Bin 1 takes x[1], A[1], B[1] and x[15]: pairs 256 of the master tables.
        p = bound.cmplx_mult((x[2], x[3]), (a[512], a[513]), 32)
        q = bound.cmplx_mult_conj((b[512], b[513]), (x[30], x[31]), 32)
        self.assertEqual(out[2:4], [(p[0] + q[0]) >> 1, (p[1] + q[1]) >> 1])
        # An input in the middle bin alone comes out of that bin alone, as half its conjugate: A is 0 and B is 1
        # there.
        self.assertEqual((a[4096], a[4097], b[4096], b[4097]), (0, 0, 2**31 - 1, 0))
        x = [0] * 32
        x[16], x[17] = 2**20, -2**21
        out = bound.split_forward(x, a, b, 32)
        self.assertEqual([i for i, v in enumerate(out) if v], [16, 17])
        self.assertTrue(abs(out[16] - 2**19) <= 1 and abs(out[17] - 2**20) <= 1)

    def test_inverse_stage(self):
        a, b = TABLES['q15']
        x = bound.inputs(5, 64, 1)
        out = bound.split_inverse(x, a, b, 16)
        self.assertEqual(len(out), 64)
        # Bin 0 takes x[0], A[0] and B[0] and the Nyquist bin x[32], the two elements past the transform length.
        p = bound.cmplx_mult_conj((x[0], x[1]), (a[0], a[1]), 16)
        q = bound.cmplx_mult((x[64], x[65]), (b[0], b[1]), 16)
        self.assertEqual(out[:2], [(p[0] + q[0]) >> 1, (p[1] - q[1]) >> 1])
        changed = list(x)
        changed[65] ^= 0x100
        self.assertNotEqual(bound.split_inverse(changed, a, b, 16)[:2], out[:2])
        self.assertEqual(bound.split_inverse(changed, a, b, 16)[2:], out[2:])

    def test_inverse_stage_subtracts_a_saturated_minus_one(self):
        # Bin 8 of 32: the second product's imaginary part is below -1, which its negation must turn into +1.
        for kind, low in (('q31', -2**31), ('q15', -2**15)):
            bits = bound.BITS[kind]
            x = [0] * 66
            x[48], x[49] = low, low
            a, b = TABLES[kind]
            self.assertEqual(bound.split_inverse(x, a, b, bits)[17], -low >> 1)
            self.assertEqual(bound.split_inverse(x, a, b, bits, upstream=True)[17], low >> 1)
        for f in (3, 5):
            self.assertEqual([n for n in bound.LENGTHS if bound.upstream_wraps(f, n, TABLES)],
                             [n for n in bound.LENGTHS if n >= 128])
        self.assertEqual(2 * 7, UPSTREAM_WRONG)

    def test_expected_words(self):
        for f in bound.SPLIT:
            name, kind, direction = bound.FUNCTIONS[f]
            inverse = bound.DIRECTIONS.index(direction)
            for n in (32, 8192):
                words = bound.expected(f, n, inverse, TABLES)
                self.assertEqual(len(words), bound.output_length(n, inverse, 'helium'))
                self.assertTrue(all(0 <= w < 2**bound.BITS[kind] for w in words))
        self.assertEqual(bound.expected(2, 32, 0, TABLES)[:4], [4255367232, 0, 29708450, 197662637])
        self.assertEqual(bound.expected(3, 32, 1, TABLES)[:3], [3728852503, 3964174684, 3777328794])


class Plan(unittest.TestCase):
    def test_counts(self):
        cases = bound.plan()
        self.assertEqual(Counter(NAMES[c[0]] for c in cases), {k: v[1] for k, v in UPSTREAM.items()})
        self.assertEqual(len(cases), 144)
        self.assertEqual(len(set(cases)), len(cases))
        self.assertEqual(bound.image_functions('helium'), (0, 1, 2, 3, 4, 5))
        self.assertEqual(bound.image_functions('scalar'), (0, 1))
        self.assertEqual(len(bound.plan(bound.image_functions('scalar'))), 72)

    def test_every_length_direction_and_initializer_runs(self):
        cases = bound.plan()
        for f in (0, 1):
            self.assertEqual({c[1:] for c in cases if c[0] == f},
                             {(n, i, g) for n in bound.LENGTHS for i in (0, 1) for g in (0, 1)})
        for f in bound.SPLIT:
            inverse = bound.DIRECTIONS.index(bound.FUNCTIONS[f][2])
            self.assertEqual({c[1:] for c in cases if c[0] == f},
                             {(n, inverse, g) for n in bound.LENGTHS for g in (0, 1)})
        self.assertEqual(bound.LENGTHS, tuple(32 << i for i in range(9)))
        self.assertIn('#define LENGTHS 9U', TEST_C)

    def test_header(self):
        cases = [(0, 32, 0, 0), (2, 32, 0, 0), (2, 32, 0, 1), (3, 32, 1, 0), (5, 64, 1, 1)]
        text = bound.header(cases, TABLES)
        self.assertIn('#define BOUND_MAX_N 8192u\n#define BOUND_CASE_COUNT 5u\n', text)
        self.assertIn('    {0, 0, 0, 32, 0},\n    {2, 0, 0, 32, 0},\n    {2, 0, 1, 32, 0},\n    {3, 1, 0, 32, 34},\n'
                      '    {5, 1, 1, 64, 66},\n', text)
        self.assertIn(f'static const uint32_t BOUND_EXPECTED[{34 + 32 + 64}] = {{\n    0xFDA3C040u, 0x00000000u,', text)
        # The scalar image has no split-stage case and an expected pool of one unused word.
        scalar = bound.header(bound.plan(bound.image_functions('scalar')))
        self.assertIn('static const uint32_t BOUND_EXPECTED[1] = {\n    0x00000000u\n};', scalar)


class Verdicts(unittest.TestCase):
    def test_pass_needs_the_line_and_no_failure(self):
        cases = bound.plan()
        line = 'PASS: 144 fixed-point RFFT input-bound cases (helium)'
        self.assertEqual(bound.pass_line(cases, 'helium'), line)
        self.assertTrue(bound.passed(line + '\n', 0, cases, 'helium'))
        self.assertFalse(bound.passed(line + '\n', 1, cases, 'helium'))
        self.assertFalse(bound.passed(line + '\nFAIL: x\n', 0, cases, 'helium'))
        self.assertFalse(bound.passed(line.replace('144', '143') + '\n', 0, cases, 'helium'))
        self.assertFalse(bound.passed(line + '\n', 0, cases, 'scalar'))
        self.assertFalse(bound.passed('', 0, cases, 'helium'))
        self.assertIn('printf("PASS: %u fixed-point RFFT input-bound cases (%s)\\n", passed, BOUND_IMAGE);', TEST_C)

    def test_upstream_reads_two_elements_past_the_forward_input(self):
        for f, n, inverse, generic in bound.plan():
            self.assertEqual(bound.upstream_reach(f, inverse, bound.TYPES), 0 if inverse else 2)
            self.assertEqual(bound.upstream_reach(f, inverse, ()), 0)
            kind = bound.FUNCTIONS[f][1]
            self.assertEqual(bound.upstream_reach(f, inverse, (kind,)), 0 if inverse else 2)
            self.assertEqual(bound.upstream_reach(f, inverse, tuple(t for t in bound.TYPES if t != kind)), 0)
        for name, (past, total) in UPSTREAM.items():
            mine = [c for c in bound.plan() if NAMES[c[0]] == name]
            self.assertEqual(len(mine), total)
            self.assertEqual(len([c for c in mine if bound.upstream_reach(c[0], c[2], bound.TYPES)]), past)

    def test_control_accepts_the_upstream_defect(self):
        cases = bound.plan()
        self.assertIsNone(bound.control_verdict(upstream_log(), cases, bound.TYPES, TABLES))
        self.assertIsNone(bound.control_verdict(upstream_log(('q15',)), cases, ('q15',), TABLES))
        self.assertIsNone(bound.control_verdict(upstream_log(('q31',)), cases, ('q31',), TABLES))
        for text in ('FAIL: %s %u of %u cases touch up to %u elements past pSrc (%u written)\\n',
                     'FAIL: %s %u of %u cases give a wrong output\\n',
                     'FAIL: %s %u of %u cases fault elsewhere than past pSrc, or beyond the room\\n',
                     'FAIL: %s fftLen=%u %s %s: touches %lu elements past pSrc (%lu written), address 0x%08lx, "\n'
                     '                       "pc 0x%08lx\\n'):
            self.assertIn(text, TEST_C)

    def test_control_rejects_anything_else(self):
        cases = bound.plan()
        log = upstream_log()
        self.assertIn('reported PASS', bound.control_verdict(
            log + 'PASS: 144 fixed-point RFFT input-bound cases (helium)\n', cases, bound.TYPES, TABLES))
        self.assertIn('FAIL summaries', bound.control_verdict(log.replace('18 of 36', '17 of 36'), cases,
                                                              bound.TYPES, TABLES))
        self.assertIn('FAIL summaries', bound.control_verdict(log.replace('up to 2', 'up to 3'), cases,
                                                              bound.TYPES, TABLES))
        self.assertIn('FAIL summaries', bound.control_verdict(log.replace('(0 written)\n', '(1 written)\n'), cases,
                                                              bound.TYPES, TABLES))
        self.assertIn('FAIL summaries', bound.control_verdict(upstream_log(('q31',)), cases, bound.TYPES, TABLES))
        self.assertIn('FAIL summaries', bound.control_verdict(log, cases, ('q15',), TABLES))
        self.assertIn('FAIL summaries', bound.control_verdict('', cases, bound.TYPES, TABLES))
        wrong = log + 'FAIL: arm_rfft_q31 3 of 36 cases give a wrong output\n'
        self.assertIn('FAIL summaries', bound.control_verdict(wrong, cases, bound.TYPES, TABLES))
        extra = log + 'FAIL: arm_rfft_q15 1 of 36 cases fault elsewhere than past pSrc, or beyond the room\n'
        self.assertIn('FAIL summaries', bound.control_verdict(extra, cases, bound.TYPES, TABLES))
        unguarded = log + 'FAIL: a read of guard 1 at 0x70038100 is not reported as its fault\n'
        self.assertIn('FAIL summaries', bound.control_verdict(unguarded, cases, bound.TYPES, TABLES))
        self.assertIn('none of the replaced', bound.control_verdict('', cases, (), TABLES))


if __name__ == '__main__':
    unittest.main()
