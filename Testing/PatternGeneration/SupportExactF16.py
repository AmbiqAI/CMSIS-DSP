# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the SupportExactF16 suite: arm_f16_to_q15 compared bit for bit with its scalar path.

Run from anywhere: python Testing/PatternGeneration/SupportExactF16.py

As SupportExactF32.py, with the float16 model of Regression/run_mve_float_to_q_exact.py: the input times 2^15 in
float16, plus or minus 0.5 in float16 when the library is built with ARM_MATH_ROUNDING, truncated toward zero and
saturated. Every input is one whose C cast is defined: no NaN, no infinity, and below 2.0 in magnitude, where the
float16 product overflows.
"""
import os
import random

import SupportExactF32 as common
from SupportExactF32 import model

FOLDER = os.path.join(common.HERE, '..', 'Patterns', 'DSP', 'Support', 'SupportExactF16')


def defined(bits):
    return not any(model.f16_to_q15(bits, rounding)[1] for rounding in (False, True))


def neighbours(bits):
    """The float16 bit pattern and the patterns one step below and above it in value."""
    def pattern(k):
        return (-k | 0x8000) if k < 0 else k

    k = -(bits & 0x7FFF) if bits >> 15 else bits
    return [pattern(k - 1), bits, pattern(k + 1)]


def f16_bits(value):
    return model.struct.unpack('<H', model.struct.pack('<e', value))[0]


def inputs():
    """The float16 inputs, as bit patterns."""
    rng = random.Random(132)
    out = []

    def around(value):
        for sign in (1.0, -1.0):
            out.extend(neighbours(f16_bits(sign * value)))

    # Either side of integers and .5 ties after scaling. A float16 has 11 significant bits: from 1024 it holds
    # no half, and adding 0.5 to an odd integer below 2048 is a tie that rounds to the even neighbour.
    for k in (0, 1, 2, 3, 127, 128, 511, 512, 1022, 1023):
        around(k / 32768.0)
        around((k + 0.5) / 32768.0)
    for k in [1024, 1025, 1027, 2045, 2047, 2048, 2050, 16384, 32736, 32752] + [rng.randrange(1024, 2048) | 1
                                                                            for _ in range(6)]:
        around(k / 32768.0)
    for value in (1.0, 1.5, 65504.0 / 32768):
        around(value)
    # Zeros and subnormals: the largest subnormal scales to just under 2.
    for bits in (0, 1, 0x0200, 0x03FF, 0x0400):
        out.extend([bits, bits | 0x8000])
    out.extend(f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(96))
    out.extend(rng.randrange(0x4000) | rng.choice((0, 0x8000)) for _ in range(32))
    return [bits for bits in out if defined(bits)]


def references(values, plan, rounding):
    return [model.f16_to_q15(bits, rounding)[0] for n, start in plan for bits in values[start:start + n]]


def patterns():
    """{file name: contents} of the suite's pattern folder."""
    values = inputs()
    plan = common.rows(len(values))
    files = {'Inputs1_f16.txt': common.render('f16', values, [repr(model.f16_from_bits(b)) for b in values]),
             'Configs1_u32.txt': common.render('u32', [v for row in plan for v in row],
                                               [name for _ in plan for name in ('blockSize', 'offset')])}
    for name, rounding in (('Ref', False), ('RefRounding', True)):
        refs = references(values, plan, rounding)
        files[f'{name}1_q15.txt'] = common.render('q15', refs, [str(v) for v in refs])
    return files


def generatePatterns():
    common.write(FOLDER, patterns())


if __name__ == '__main__':
    generatePatterns()
