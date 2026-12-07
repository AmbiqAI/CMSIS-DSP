# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the DistanceClassF16 and DistanceClassF32 suites: arm_jensenshannon_distance_f16 and
arm_jensenshannon_distance_f32 at the inputs Arm's DistanceTests patterns leave out: subnormals, the largest
values, and means from 2^126 (2^14 in float16) up, in either vector.

Run from anywhere: python Testing/PatternGeneration/DistanceClass.py

The ordinary values and the special pairs are those of Regression/run_mve_jensenshannon_special.py, which is
imported, not copied; the pairs marked exact there, which the Helium loops hand to the plain C computation,
except those whose plain C sum is not a finite number of either sign (zeros, negatives, infinities, NaN,
underflowing quotients): -ffast-math leaves their result to the compiler. The references model the plain C
path in IEEE arithmetic, each operation rounded to the kernel's type (the float16 logarithm is taken in
float32), and the suite holds each result to the bound of Arm's DistanceTests for the type.

Each configuration row is a call: its blockSize, the row of ordinary values it starts from, and the position
and the number of the special pair it puts there. Every pair meets a lane of a whole Helium vector, the second
of two, the predicated tail and the one-element call.
"""
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_mve_jensenshannon_special as model  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Distance')
FORMATS = {'f16': ('H', 4), 'f32': ('W', 8), 'u32': ('W', 8)}
LANES = {'f16': 8, 'f32': 4}


def from_bits(kind, bits):
    code, word = model.PACK[kind]
    return struct.unpack(code, struct.pack(word, bits))[0]


def rounded(kind, value):
    """value rounded to the type, to nearest and ties to even; an infinity beyond its range."""
    if value != value or math.isinf(value):
        return value
    try:
        return struct.unpack(model.PACK[kind][0], struct.pack(model.PACK[kind][0], value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def logarithm(x):
    if x != x or x < 0.0:
        return math.nan
    return -math.inf if x == 0.0 else rounded('f32', math.log(x))


def distance(kind, a, b):
    """The plain C result for the inputs a and b (values), or None when its sum is not finite."""
    r = lambda v: rounded(kind, v)  # noqa: E731
    left = right = 0.0
    for x, y in zip(a, b):
        t = r(r(x + y) / 2.0)
        for v, side in ((x, 'left'), (y, 'right')):
            if t == 0.0 or math.isinf(t):
                return None
            term = r(v * r(logarithm(r(v / t))))
            if side == 'left':
                left = r(left + term)
            else:
                right = r(right + term)
            if not math.isfinite(left) or not math.isfinite(right):
                return None
    total = r(left + right)
    if not math.isfinite(total):
        return None
    half = r(total / 2.0)
    return r(math.sqrt(half)) if half >= 0.0 else 0.0


def shapes(kind, pair):
    """(blockSize, position) of the calls of a special pair."""
    lanes = LANES[kind]
    return [(lanes, pair % lanes), (2 * lanes - 1, lanes + pair % (lanes - 1)), (1, 0),
            (2 * lanes + 1, lanes + pair % lanes)]


def vectors(kind, base, n, position, pair):
    a, b = (list(v[:n]) for v in base)
    a[position], b[position] = model.PAIRS[kind][pair][:2]
    return [from_bits(kind, x) for x in a], [from_bits(kind, x) for x in b]


def plan(kind):
    """(blockSize, base row, position, pair, reference bits) of every call of an exact pair whose plain C sum is
    finite."""
    rows = model.base_rows(kind)
    out = []
    for pair, (_, _, exact) in enumerate(model.PAIRS[kind]):
        if not exact:
            continue
        for k, (n, position) in enumerate(shapes(kind, pair)):
            row = (pair + k) % model.BASE_ROWS
            reference = distance(kind, *vectors(kind, rows[row], n, position, pair))
            if reference is not None and math.isfinite(reference):
                out.append((n, row, position, pair, model.to_bits(kind, reference)))
    return out


def render(kind, values, comments):
    letter, digits = FORMATS[kind]
    lines = [letter, str(len(values))]
    for value, comment in zip(values, comments):
        lines += [f'// {comment}', f'0x{value:0{digits}X}']
    return '\n'.join(lines) + '\n'


def named(kind, values):
    return render(kind, values, [repr(from_bits(kind, bits)) for bits in values])


def patterns(kind):
    """{file name: contents} of the pattern folder of a type."""
    rows, calls = model.base_rows(kind), plan(kind)
    return {f'BaseA1_{kind}.txt': named(kind, [v for a, _ in rows for v in a]),
            f'BaseB1_{kind}.txt': named(kind, [v for _, b in rows for v in b]),
            f'Pairs1_{kind}.txt': named(kind, [v for a, b, _ in model.PAIRS[kind] for v in (a, b)]),
            'Configs1_u32.txt': render('u32', [v for call in calls for v in call[:4]],
                                       [label for _ in calls for label in ('blockSize', 'base row', 'position',
                                                                           'pair')]),
            f'Refs1_{kind}.txt': named(kind, [call[4] for call in calls])}


def folder(kind):
    return os.path.join(FOLDER, f'DistanceClass{kind.upper()}')


def generatePatterns():
    for kind in model.TYPES:
        os.makedirs(folder(kind), exist_ok=True)
        for name, text in patterns(kind).items():
            with open(os.path.join(folder(kind), name), 'w') as out:
                out.write(text)


if __name__ == '__main__':
    generatePatterns()
