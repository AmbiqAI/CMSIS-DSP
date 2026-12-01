# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the FastMathClassF16 suite: arm_vlog_f16 and arm_vexp_f16 at the inputs Arm's FastMathF16
patterns leave out: zeros, subnormals, negatives, infinities, NaN, and for the exponential the overflow threshold
and the underflow range.

Run from anywhere: python Testing/PatternGeneration/FastMathClassF16.py

The inputs and the references come from the model of Regression/run_mve_fast_math_f16_exact.py, which is
imported, not copied: logf and expf of the float16 input, rounded to float16. The suite compares the class of an
infinite or NaN reference, and holds a finite result to the bound of FastMathF16 where every path meets it (the
logarithm of a subnormal, the exponential of an input up to zero).

Each configuration row is a call: its blockSize and the offset of its first input. Every input meets a whole
vector (blockSize 8 at every offset) and a scalar tail (blockSize 1 at every offset); the other sizes cover the
empty call and each remainder of the Helium loop.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_mve_fast_math_f16_exact as model  # noqa: E402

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
    return files


def generatePatterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, text in patterns().items():
        with open(os.path.join(FOLDER, name), 'w') as out:
            out.write(text)


if __name__ == '__main__':
    generatePatterns()
