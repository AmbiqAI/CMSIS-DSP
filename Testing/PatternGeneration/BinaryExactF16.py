# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the BinaryExactF16 suite: arm_mat_cmplx_mult_f16 on inputs whose products and sums are exact, at
every remainder of its row and column loops and in its 1x1 to 4x4 routines, with and without an infinity or a NaN
at the start of the rows next to the ones checked.

Run from anywhere: python Testing/PatternGeneration/BinaryExactF16.py

The inputs and the references come from the model of Regression/run_mve_mat_cmplx_mult_tail.py, which is imported,
not copied, and which runs the same kernel on Corstone-300 against MPU guards. The inputs are small multiples of
1/4, so a finite reference is exact in any order of summation; a row of A that starts with an infinity or a NaN
has the outputs IEEE 754 gives in any order (NaN, or an infinity of one sign), and the rows between such rows keep
their finite outputs.

A configuration row is a call: (rows of A, columns of A, columns of B, offset of A, offset of B). A is stored per
call, with its non-finite elements; B is stored per shape.
"""
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_mve_mat_cmplx_mult_tail as model  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Matrix', 'Binary', 'BinaryExactF16')
KIND = 'f16'
# One and two columns of B at every shape of A, then the 3x3 and 4x4 routines.
SHAPES = tuple((r, i, c) for r in model.ROWS for i in model.INNER for c in (1, 2)) + ((3, 3, 3), (4, 4, 4))
# Every row but the first starts with a non-finite element in one of the two.
VARIANTS = ('finite', 'inf-odd', 'nan-even')
# kind: (width letter of the pattern file, hex digits)
FORMATS = {'f16': ('H', 4), 'u32': ('W', 8)}


def calls():
    """(rows, inner, cols, variant) of every call."""
    return [(r, i, c, v) for r, i, c in SHAPES for v in VARIANTS
            if v == 'finite' or model.poisoned_rows(r, v)]


def input_bits(value):
    """The float16 bits of an input: an infinity, the quiet NaN or an exact finite value."""
    if value in (float('inf'), float('-inf')):
        return model.INF_BITS[KIND] | (model.SIGN_BIT[KIND] if value < 0 else 0)
    return model.float_bits(KIND, value)


def tables():
    """(configuration words, A pool, B pool, references) of the calls."""
    configs, a_pool, b_pool, refs = [], [], [], []
    b_offset = {}
    for r, i, c, v in calls():
        a, b = model.float_inputs(KIND, r, i, c, v)
        if (r, i, c) not in b_offset:
            b_offset[(r, i, c)] = len(b_pool)
            b_pool += [input_bits(x) for x in b]
        configs += [r, i, c, len(a_pool), b_offset[(r, i, c)]]
        a_pool += [input_bits(x) for x in a]
        refs += model.expected(KIND, r, i, c, v)
    return configs, a_pool, b_pool, refs


def render(kind, values, comments):
    letter, digits = FORMATS[kind]
    lines = [letter, str(len(values))]
    for value, comment in zip(values, comments):
        lines += [f'// {comment}', f'0x{value:0{digits}X}']
    return '\n'.join(lines) + '\n'


def describe(bits):
    """A float16 value for a pattern comment."""
    if bits & 0x7FFF > model.INF_BITS[KIND]:
        return 'nan'
    if bits & 0x7FFF == model.INF_BITS[KIND]:
        return '-inf' if bits & model.SIGN_BIT[KIND] else 'inf'
    return repr(struct.unpack('<e', struct.pack('<H', bits))[0])


def patterns():
    """{file name: contents} of the suite's pattern folder."""
    configs, a_pool, b_pool, refs = tables()
    labels = ('rows', 'inner', 'columns', 'offset of A', 'offset of B')
    return {
        'Configs1_u32.txt': render('u32', configs, [labels[n % len(labels)] for n in range(len(configs))]),
        'InputsA1_f16.txt': render('f16', a_pool, [describe(b) for b in a_pool]),
        'InputsB1_f16.txt': render('f16', b_pool, [describe(b) for b in b_pool]),
        'Refs1_f16.txt': render('f16', refs, [describe(b) for b in refs]),
    }


def generatePatterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, text in patterns().items():
        with open(os.path.join(FOLDER, name), 'w') as out:
            out.write(text)


if __name__ == '__main__':
    generatePatterns()
