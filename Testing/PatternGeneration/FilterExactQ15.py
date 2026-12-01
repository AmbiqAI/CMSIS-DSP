# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the FilterExactQ15 suite: arm_biquad_cascade_df1_q15 compared bit for bit with its plain C path.

Run from anywhere: python Testing/PatternGeneration/FilterExactQ15.py

The pools, the cases and the references are those of Regression/run_mve_biquad_q15_exact.py, imported from
there: the five 2.30 products are added exactly, the sum is shifted right by 15 - postShift, truncating, and
saturated to 16 bits. A configuration row is (stages, postShift, blockSize, seeded, input offset, coefficient
offset, state offset); its references are the outputs of two calls of blockSize samples, then the 4 * stages
final state words. A seeded case starts from the state at its state offset in the inputs instead of zeros.

The cases reach every branch of the Helium kernel: blockSize 0, which returns at once, every remainder of four
below, at and above blockSize 10, where it starts loading whole vectors, and one to three stages, the later
ones in place.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_mve_biquad_q15_exact as model  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Filtering', 'EXACT', 'FilterExactQ15')


def pattern(values, kind):
    """The text of a pattern file: 16-bit words for 'q15', 32-bit for 'u32'."""
    if kind == 'q15':
        if not all(-2**15 <= v < 2**15 for v in values):
            raise ValueError('a q15 pattern value is out of range')
        body = ''.join('// %d\n0x%04X\n' % (v, v & 0xFFFF) for v in values)
        return 'H\n%d\n' % len(values) + body
    if not all(0 <= v < 2**32 for v in values):
        raise ValueError('a u32 pattern value is out of range')
    return 'W\n%d\n' % len(values) + ''.join('// %d\n0x%08X\n' % (v, v) for v in values)


def patterns():
    """{file name: text} for the suite's four pattern files."""
    x, c = model.pools()
    configs, refs = [], []
    for stages, shift, n, seeded, _, xo, co, so, values in model.cases(x, c):
        configs.extend((stages, shift, n, seeded, xo, co, so))
        refs.extend(values)
    return {'Inputs1_q15.txt': pattern(x, 'q15'), 'Coefs1_q15.txt': pattern(c, 'q15'),
            'BiquadConfigs1_u32.txt': pattern(configs, 'u32'), 'BiquadRefs1_q15.txt': pattern(refs, 'q15')}


def generatePatterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, text in patterns().items():
        with open(os.path.join(FOLDER, name), 'w') as f:
            f.write(text)


if __name__ == '__main__':
    generatePatterns()
