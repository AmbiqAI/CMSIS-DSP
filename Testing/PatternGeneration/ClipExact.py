# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the ClipExact and ClipExactF16 suites: arm_clip_q7, _q15, _q31, _f32 and _f16 compared bit for bit
with their scalar path.

Run from anywhere: python Testing/PatternGeneration/ClipExact.py

The reference of an element x is the scalar path's: high when x > high, else low when x < low, else x. The block
sizes 0 to 64, 100, 255 and 257 reach every branch of the Helium kernels (the unrolled pair loop, the pair after
it, a remainder of one whole vector or more and the predicated tail) for every vector length. Each call takes one
of five bound pairs, with low <= high. The float inputs and bounds hold no zero, NaN or infinity: on a zero the
Helium vmaxnm/vminnm and the scalar comparisons may give zeros of different signs.
"""
import os
import random
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
PATTERNS = os.path.join(HERE, '..', 'Patterns', 'DSP', 'BasicMaths')
FOLDERS = {'ClipExact': ('q7', 'q15', 'q31', 'f32'), 'ClipExactF16': ('f16',)}
SIZES = tuple(range(65)) + (100, 255, 257)
POOL = 320
FORMATS = {'f32': ('W', 8), 'u32': ('W', 8), 'q31': ('W', 8), 'q15': ('H', 4), 'f16': ('H', 4), 'q7': ('B', 2)}
BITS = {'q7': 8, 'q15': 16, 'q31': 32}
BOUNDS = {
    'q7': [(-60, 50), (-128, 127), (5, 5), (-1, 0), (-100, -20)],
    'q15': [(-15000, 12500), (-32768, 32767), (1234, 1234), (-1, 0), (-30000, -2000)],
    'q31': [(-1000000000, 800000000), (-2 ** 31, 2 ** 31 - 1), (123456789, 123456789), (-1, 0),
            (-2000000000, -100000000)],
    'f32': [(-1.5, 1.25), (-0.125, 0.5), (0.75, 0.75), (-3.0, -1.0), (2.0 ** -10, 2.0)],
    'f16': [(-1.5, 1.25), (-0.125, 0.5), (0.75, 0.75), (-3.0, -1.0), (2.0 ** -10, 2.0)],
}


def narrow(value, kind):
    """The value as stored in the element type."""
    if kind == 'f32':
        return struct.unpack('<f', struct.pack('<f', value))[0]
    if kind == 'f16':
        return struct.unpack('<e', struct.pack('<e', value))[0]
    return value


def bits(value, kind):
    if kind == 'f32':
        return struct.unpack('<I', struct.pack('<f', value))[0]
    if kind == 'f16':
        return struct.unpack('<H', struct.pack('<e', value))[0]
    return value


def pool(kind, rng):
    """POOL inputs: the bounds themselves, the type's extremes and random values on both sides of every bound."""
    values = [v for pair in BOUNDS[kind] for v in pair]
    if kind in BITS:
        lo, hi = -2 ** (BITS[kind] - 1), 2 ** (BITS[kind] - 1) - 1
        values += [lo, hi, lo + 1, hi - 1, 1, -2]
        while len(values) < POOL:
            values.append(rng.randint(lo, hi))
    else:
        values += [-4.0, 3.75, 2.0 ** -12, -(2.0 ** -12)]
        while len(values) < POOL:
            v = narrow(rng.uniform(-4.0, 4.0) if rng.random() < 0.7 else rng.uniform(-0.25, 0.25), kind)
            if v != 0.0:
                values.append(v)
    values = values[:POOL]
    rng.shuffle(values)
    return values


def rows(rng):
    """(blockSize, offset of its first input, bound pair) for every call."""
    return [(n, rng.randint(0, POOL - n), r % len(BOUNDS['q7'])) for r, n in enumerate(SIZES)]


def clip(x, low, high):
    return high if x > high else (low if x < low else x)


def render(kind, values, comments):
    letter, digits = FORMATS[kind]
    mask = 16 ** digits - 1
    lines = [letter, str(len(values))]
    for value, comment in zip(values, comments):
        lines += [f'// {comment}', f'0x{bits(value, kind) & mask:0{digits}X}']
    return '\n'.join(lines) + '\n'


def patterns():
    """{folder: {file name: contents}}."""
    rng = random.Random(47)
    plan = rows(rng)
    configs = render('u32', [v for row in plan for v in row],
                     [name for _ in plan for name in ('blockSize', 'offset', 'bounds')])
    out = {}
    for folder, kinds in FOLDERS.items():
        files = {'Configs1_u32.txt': configs}
        for kind in kinds:
            x = pool(kind, random.Random(f'{kind}-inputs'))
            bounds = [narrow(v, kind) for pair in BOUNDS[kind] for v in pair]
            refs = [clip(v, bounds[2 * b], bounds[2 * b + 1]) for n, start, b in plan for v in x[start:start + n]]
            files[f'Inputs1_{kind}.txt'] = render(kind, x, [repr(v) for v in x])
            files[f'Bounds1_{kind}.txt'] = render(kind, bounds, [('low ' if i % 2 == 0 else 'high ') + repr(v)
                                                                 for i, v in enumerate(bounds)])
            files[f'Ref1_{kind}.txt'] = render(kind, refs, [repr(v) for v in refs])
        out[folder] = files
    return out


def generatePatterns():
    for folder, files in patterns().items():
        path = os.path.join(PATTERNS, folder)
        os.makedirs(path, exist_ok=True)
        for name, text in files.items():
            with open(os.path.join(path, name), 'w') as f:
                f.write(text)


if __name__ == '__main__':
    generatePatterns()
