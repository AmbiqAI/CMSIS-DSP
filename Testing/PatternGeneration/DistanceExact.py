# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the DistanceExactF32 and DistanceExactF16 suites: arm_chebyshev_distance_f32, _f64 and _f16 at
blockSize 0 to 5, 7 to 9 and 15 to 17, the sizes around the Helium vector widths and their tails.

Run from anywhere: python Testing/PatternGeneration/DistanceExact.py

Each case has its own inputs, concatenated in the order of Sizes. The inputs are multiples of 1/256 in [-4, 4], so
every difference is exact in float16, float32 and float64 and the reference, the largest |a - b| (0 for blockSize
0), is the same in each type and on every path.
"""
import os
import random
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Distance')
SIZES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17)
FORMATS = {'f64': ('D', '<d', '<Q', 16), 'f32': ('W', '<f', '<I', 8), 'f16': ('H', '<e', '<H', 4)}


def cases():
    """(blockSize, a, b, reference) for each size."""
    rng = random.Random(20261207)
    rows = []
    for n in SIZES:
        a = [rng.randint(-1024, 1024) / 256 for _ in range(n)]
        b = [rng.randint(-1024, 1024) / 256 for _ in range(n)]
        rows.append((n, a, b, max((abs(x - y) for x, y in zip(a, b)), default=0.0)))
    return rows


def pattern(values, kind):
    """The text of a pattern file: float bit patterns of the kind, or 32-bit integers for 'u32'."""
    if kind == 'u32':
        return 'W\n%d\n' % len(values) + ''.join('// %d\n0x%08X\n' % (v, v) for v in values)
    tag, fmt, word, digits = FORMATS[kind]
    out = []
    for v in values:
        bits = struct.unpack(word, struct.pack(fmt, v))[0]
        if struct.unpack(fmt, struct.pack(word, bits))[0] != v:
            raise ValueError(f'{v} is not exact in {kind}')
        out.append('// %s\n0x%0*X\n' % (v, digits, bits))
    return '%s\n%d\n' % (tag, len(values)) + ''.join(out)


def patterns():
    """{(folder, file name): text} for the suites' pattern files."""
    rows = cases()
    a = [x for r in rows for x in r[1]]
    b = [x for r in rows for x in r[2]]
    refs = [r[3] for r in rows]
    files = {}
    for folder, kinds in (('DistanceExactF32', ('f32', 'f64')), ('DistanceExactF16', ('f16',))):
        files[(folder, 'Sizes1_u32.txt')] = pattern(list(SIZES), 'u32')
        for kind in kinds:
            files[(folder, f'InputA1_{kind}.txt')] = pattern(a, kind)
            files[(folder, f'InputB1_{kind}.txt')] = pattern(b, kind)
            files[(folder, f'Ref1_{kind}.txt')] = pattern(refs, kind)
    return files


def generatePatterns():
    for (folder, name), text in patterns().items():
        os.makedirs(os.path.join(FOLDER, folder), exist_ok=True)
        with open(os.path.join(FOLDER, folder, name), 'w') as f:
            f.write(text)


if __name__ == '__main__':
    generatePatterns()
