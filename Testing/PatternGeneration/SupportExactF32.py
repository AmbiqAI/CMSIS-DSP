# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the SupportExactF32 suite: arm_float_to_q7, arm_float_to_q15 and arm_float_to_q31 compared bit
for bit with their scalar paths.

Run from anywhere: python Testing/PatternGeneration/SupportExactF32.py

The references come from the model of Regression/run_mve_float_to_q_exact.py, which is imported, not copied: the
input times 2^7, 2^15 or 2^31 in float, plus or minus 0.5 in float when the library is built with
ARM_MATH_ROUNDING, truncated toward zero and saturated. There is one reference file per kernel for each of the two
builds; the suite asks the library which one it is.

The suite also runs where only the plain C path exists (the host and Cortex-M4 variants), so every input is one
whose C cast is defined in all three kernels and both builds: no NaN, no infinity, and less than 2^15 after the
Q7 scaling and the added half. The block sizes reach the vector loop and the tail of each Helium kernel (4, 8
and 16 elements a pass), and the blocks are placed so that every input meets both in every kernel.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_mve_float_to_q_exact as model  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Support', 'SupportExactF32')
SIZES = (0, 1, 3, 4, 7, 8, 15, 16, 17, 33)
KERNELS = ('q7', 'q15', 'q31')
# kind: (width letter of the pattern file, hex digits)
FORMATS = {'f32': ('W', 8), 'u32': ('W', 8), 'q31': ('W', 8), 'q15': ('H', 4), 'f16': ('H', 4), 'q7': ('B', 2)}


def defined(bits):
    return not any(model.float_to_q(kernel, bits, rounding)[1] for kernel in KERNELS for rounding in (False, True))


def inputs():
    """The float32 inputs, as bit patterns."""
    rng = random.Random(131)
    out = []

    def around(value):
        for sign in (1.0, -1.0):
            out.extend(model.neighbours(model.f32_bits(model.narrow(sign * value, 'f'))))

    # Either side of integers and .5 ties of each scale: near zero, mid-range and at full scale.
    for shift, integers in ((7, (0, 1, 2, 63, 64, 126, 127, 128)),
                            (15, (0, 1, 2, 255, 16384, 32766, 32767, 32768)),
                            (31, (0, 1, 2, 2 ** 22, 2 ** 23 - 1, 2 ** 23))):
        for k in integers:
            around(k / 2.0 ** shift)
            around((k + 0.5) / 2.0 ** shift)
    # Q31 integers of 24 significant bits: adding 0.5f to an odd one is a tie that rounds to the even neighbour.
    for k in [2 ** 23 + 1, 2 ** 23 + 3, 2 ** 24 - 1] + [rng.randrange(2 ** 23, 2 ** 24) | 1 for _ in range(3)]:
        around(k / 2.0 ** 31)
    for value in (1.0, 2.0, 127.0 / 128, 32767.0 / 32768, 255.0, 2.0 ** 24 / 2 ** 31, 2.0 ** 30 / 2 ** 31):
        around(value)
    # Zeros, subnormals and the smallest normal.
    for bits in (0, 1, 0x00400000, 0x007FFFFF, 0x00800000):
        out.extend([bits, bits | 0x80000000])
    for limit, count in ((1.0, 96), (2.5, 32), (200.0, 32)):
        out.extend(model.f32_bits(model.narrow(rng.uniform(-limit, limit), 'f')) for _ in range(count))
    return [bits for bits in out if defined(bits)]


def stride(n):
    """Distance between the blocks of n inputs."""
    if n == 0:
        return 211
    if n <= 8:
        return n
    return 5 if n < 32 else 11


def rows(count, sizes=SIZES, step=stride):
    """(blockSize, offset of its first input) for every call."""
    return [(n, start) for n in sizes for start in model.starts(n, step(n), count)]


def references(kernel, values, plan, rounding):
    """Expected outputs of every call, one after the other."""
    return [model.float_to_q(kernel, bits, rounding)[0] for n, start in plan for bits in values[start:start + n]]


def render(kind, values, comments):
    letter, digits = FORMATS[kind]
    mask = 16 ** digits - 1
    lines = [letter, str(len(values))]
    for value, comment in zip(values, comments):
        lines += [f'// {comment}', f'0x{value & mask:0{digits}X}']
    return '\n'.join(lines) + '\n'


def patterns():
    """{file name: contents} of the suite's pattern folder."""
    values = inputs()
    plan = rows(len(values))
    files = {'Inputs1_f32.txt': render('f32', values, [repr(model.f32_from_bits(b)) for b in values]),
             'Configs1_u32.txt': render('u32', [v for row in plan for v in row],
                                        [name for _ in plan for name in ('blockSize', 'offset')])}
    for kernel in KERNELS:
        for name, rounding in (('Ref', False), ('RefRounding', True)):
            refs = references(kernel, values, plan, rounding)
            files[f'{name}1_{kernel}.txt'] = render(kernel, refs, [str(v) for v in refs])
    return files


def write(folder, files):
    os.makedirs(folder, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(folder, name), 'w') as out:
            out.write(text)


def generatePatterns():
    write(FOLDER, patterns())


if __name__ == '__main__':
    generatePatterns()
