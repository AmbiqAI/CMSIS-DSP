# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the FastMathClassF16 suite: arm_vlog_f16, arm_vexp_f16 and arm_vinverse_f16 at the inputs Arm's
FastMathF16 patterns leave out: zeros, subnormals, negatives, infinities, NaN, for the exponential the overflow
threshold and the underflow range, and for the reciprocal the magnitudes from 2^14 up and the significands of all
ones.

Run from anywhere: python Testing/PatternGeneration/FastMathClassF16.py

The inputs and the references come from the model of Regression/run_mve_fast_math_f16_exact.py, which is
imported, not copied: logf and expf of the float16 input, rounded to float16. The suite compares the class of an
infinite or NaN reference, and holds a finite result to the bound of FastMathF16 where every path meets it (the
logarithm of a subnormal, the exponential of an input up to zero). The reciprocal's references come from the model
of Regression/run_mve_vinverse_f16.py, 1/x rounded to float16, which every path returns bit for bit.

Each configuration row is a call: its blockSize and the offset of its first input. Every input meets a whole
vector (blockSize 8 at every offset) and a scalar tail (blockSize 1 at every offset); the other sizes cover the
empty call and each remainder of the Helium loop.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_mve_fast_math_f16_exact as model  # noqa: E402
import run_mve_vinverse_f16 as inverse  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'FastMath', 'FastMathClassF16')
EVERY_OFFSET = (1, model.LANES)
SIZES = (0, 2, 3, 4, 5, 6, 7, 9, 12, 14, 15, 16, 17, 23)
STRIDE = 5
NAMES = ('Log', 'Exp')
# kind: (width letter of the pattern file, hex digits)
FORMATS = {'f16': ('H', 4), 'u32': ('W', 8)}


def rows(count):
    """(blockSize, offset of its first input) for every call on count inputs."""
    out = [(n, start) for n in EVERY_OFFSET for start in range(count - n + 1)]
    for n in SIZES:
        last = count - n
        out += [(n, start) for start in sorted(set(range(0, last + 1, STRIDE)) | {last})]
    return out


def inverse_edges():
    """Bits of the reciprocal's inputs: zeros, subnormals (whose reciprocal overflows up to 2^-16), the smallest
    normal, significands of all ones, ordinary values, 2^14 and the magnitudes either side of it, the largest
    finite value, infinities and NaN, each with both signs; eight normals in a row, so that a whole vector of them
    meets the Helium loop at the offsets around them."""
    magnitudes = [0x0000, 0x0001, 0x00FF, 0x0100, 0x0101, 0x03FF, 0x0400, 0x07FF, 0x3FFF, 0x3C00, 0x3555, 0x4900,
                  0x73FF, 0x7400, 0x7401, 0x7BFF, 0x7C00, 0x7E00]
    normals = [0x3C01, 0x4248, 0x2E66, 0x5640, 0x0BFF, 0x63FF, 0x1555, 0x3800]
    return [m | s for m in magnitudes for s in (0, 0x8000)] + normals + [m | 0x8000 for m in normals]


def inverse_reference(bits):
    return inverse.expected(bits & 0x7FFF) ^ (bits & 0x8000)


def references(fn, values, plan):
    """Expected outputs of every call, one after the other."""
    return [model.REFERENCES[fn](bits) for n, start in plan for bits in values[start:start + n]]


def render(kind, values, comments):
    letter, digits = FORMATS[kind]
    lines = [letter, str(len(values))]
    for value, comment in zip(values, comments):
        lines += [f'// {comment}', f'0x{value:0{digits}X}']
    return '\n'.join(lines) + '\n'


def patterns():
    """{file name: contents} of the suite's pattern folder."""
    files = {}
    for fn, name in enumerate(NAMES):
        values = model.EDGES[fn]()
        plan = rows(len(values))
        refs = references(fn, values, plan)
        files[f'{name}Inputs1_f16.txt'] = render('f16', values, [repr(model.f16_from_bits(b)) for b in values])
        files[f'{name}Configs1_u32.txt'] = render('u32', [v for row in plan for v in row],
                                                  [label for _ in plan for label in ('blockSize', 'offset')])
        files[f'{name}Refs1_f16.txt'] = render('f16', refs, [repr(model.f16_from_bits(b)) for b in refs])
    values = inverse_edges()
    plan = rows(len(values))
    refs = [inverse_reference(bits) for n, start in plan for bits in values[start:start + n]]
    files['InverseInputs1_f16.txt'] = render('f16', values, [repr(model.f16_from_bits(b)) for b in values])
    files['InverseConfigs1_u32.txt'] = render('u32', [v for row in plan for v in row],
                                              [label for _ in plan for label in ('blockSize', 'offset')])
    files['InverseRefs1_f16.txt'] = render('f16', refs, [repr(model.f16_from_bits(b)) for b in refs])
    return files


def generatePatterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, text in patterns().items():
        with open(os.path.join(FOLDER, name), 'w') as out:
            out.write(text)


if __name__ == '__main__':
    generatePatterns()
