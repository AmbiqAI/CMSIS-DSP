# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the SortExactF32 suite: arm_sort_f32 with each of its six algorithms and arm_merge_sort_f32 at
every blockSize from 0, in place and out of place, in both directions.

Run from anywhere: python Testing/PatternGeneration/SortExactF32.py

The inputs, the cases and the references are those of Regression/run_spline_sort_bounds.py, imported from there:
a sort only moves its inputs, so the reference is the sorted input, exact on every variant. A configuration row
is (direction, in place, blockSize, input offset, mode). Bubble, heap, insertion, quick, selection and merge sort
share one set of rows and references; the bitonic sort has its own, because it sorts powers of two only and its
plain C path orders a descending sort of four or more elements wrongly: such a row has mode 1 and an ascending
reference, and the suite sorts the output before comparing, so only the values are checked.

BitonicLarge holds the multiplier of an input permutation of 0..n-1, then the sizes n the suite sorts in place:
the bitonic sort counted its passes in 16 bits and never returned from 32768 elements.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_spline_sort_bounds as model  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Support', 'SortExactF32')


def pattern(values, kind):
    """The text of a pattern file of 32-bit words: float32 bit patterns for 'f32', integers for 'u32'."""
    if kind == 'f32':
        return 'W\n%d\n' % len(values) + ''.join('// %s\n0x%08X\n' % (float(v), model.f32_bits(v)) for v in values)
    if not all(0 <= v < 2**32 for v in values):
        raise ValueError('a u32 pattern value is out of range')
    return 'W\n%d\n' % len(values) + ''.join('// %d\n0x%08X\n' % (v, v) for v in values)


def tables(rows, alg):
    """(configuration words, references) of one algorithm's rows."""
    configs, refs = [], []
    for row_alg, direction, inplace, n, xo, mode, expected in rows:
        if row_alg == alg:
            configs.extend((direction, inplace, n, xo, mode))
            refs.extend(expected)
    return configs, refs


def patterns():
    """{file name: text} for the suite's pattern files."""
    pool = model.sort_pool()
    rows = model.sort_cases(pool)
    shared = tables(rows, model.BITONIC + 1)
    for alg in range(model.BITONIC + 2, len(model.SORT_NAMES)):
        if tables(rows, alg) != shared:
            raise ValueError(f'{model.SORT_NAMES[alg]} does not share the common rows')
    bitonic = tables(rows, model.BITONIC)
    for n in model.BITONIC_LARGE:
        model.bitonic_large_input(n)
    return {'Inputs1_f32.txt': pattern(pool, 'f32'),
            'Configs1_u32.txt': pattern(shared[0], 'u32'), 'Refs1_f32.txt': pattern(shared[1], 'f32'),
            'BitonicConfigs1_u32.txt': pattern(bitonic[0], 'u32'), 'BitonicRefs1_f32.txt': pattern(bitonic[1], 'f32'),
            'BitonicLarge1_u32.txt': pattern([model.BITONIC_MULTIPLIER, *model.BITONIC_LARGE], 'u32')}


def generatePatterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, text in patterns().items():
        with open(os.path.join(FOLDER, name), 'w') as f:
            f.write(text)


if __name__ == '__main__':
    generatePatterns()
