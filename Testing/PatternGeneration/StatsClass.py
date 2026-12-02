# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the StatsClassF16 and StatsClassF32 suites: arm_kullback_leibler_f16 and
arm_kullback_leibler_f32 at the inputs Arm's StatsTests patterns leave out: zeros, subnormals, the largest
values, negatives, infinities and NaN in either vector.

Run from anywhere: python Testing/PatternGeneration/StatsClass.py

The special values, the ordinary values around them and the references come from the model of
Regression/run_mve_kullback_leibler_special.py, which is imported, not copied: the plain C expression,
pA * logf(pB / pA) summed and negated, in IEEE arithmetic. The suite asks a NaN for a NaN reference, the same
infinity for an infinite one, and a finite result within the bound of the Kullback-Leibler test of StatsTests
for a finite one.

Each configuration row is a call: its blockSize, the row of ordinary values it starts from, and the position
and the number of the special pair it puts there. Every pair meets a lane of the Helium loop (a whole vector,
and the second of two), the scalar tail after a vector, and the one-element call.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_mve_kullback_leibler_special as model  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Stats')
# kind: (width letter of the pattern file, hex digits)
FORMATS = {'f16': ('H', 4), 'f32': ('W', 8), 'u32': ('W', 8)}


def shapes(kind, pair):
    """(blockSize, position) of the calls of a special pair."""
    lanes = model.LANES[kind]
    return [(lanes, pair % lanes), (2 * lanes - 1, lanes + pair % (lanes - 1)), (1, 0),
            (2 * lanes + 1, lanes + pair % lanes)]


def rows(kind):
    """(blockSize, base row, position, pair) of every call whose class the model settles and whose finite
    result it holds to the bound."""
    base = model.base_rows(kind)
    out = []
    for pair in range(len(model.pairs(kind))):
        for k, (n, position) in enumerate(shapes(kind, pair)):
            case = (n, (pair + k) % model.BASE_ROWS, [(position, pair)])
            a, b = model.vectors(kind, base, case)
            if model.settled(kind, a, b) and model.bounded(kind, a):
                out.append((n, case[1], position, pair))
    return out


def references(kind, plan):
    base = model.base_rows(kind)
    return [model.expected(kind, base, (n, row, [(position, pair)]))[1] for n, row, position, pair in plan]


def render(kind, values, comments):
    letter, digits = FORMATS[kind]
    lines = [letter, str(len(values))]
    for value, comment in zip(values, comments):
        lines += [f'// {comment}', f'0x{value:0{digits}X}']
    return '\n'.join(lines) + '\n'


def named(kind, values):
    return render(kind, values, [repr(model.from_bits(kind, bits)) for bits in values])


def patterns(kind):
    """{file name: contents} of the pattern folder of a type."""
    base = model.base_rows(kind)[:model.BASE_ROWS]
    plan = rows(kind)
    return {f'BaseA1_{kind}.txt': named(kind, [v for a, _ in base for v in a]),
            f'BaseB1_{kind}.txt': named(kind, [v for _, b in base for v in b]),
            f'Pairs1_{kind}.txt': named(kind, [v for pair in model.pairs(kind) for v in pair]),
            'Configs1_u32.txt': render('u32', [v for row in plan for v in row],
                                       [label for _ in plan for label in ('blockSize', 'base row', 'position',
                                                                           'pair')]),
            f'Refs1_{kind}.txt': named(kind, references(kind, plan))}


def folder(kind):
    return os.path.join(FOLDER, f'StatsClass{kind.upper()}')


def generatePatterns():
    for kind in model.TYPES:
        os.makedirs(folder(kind), exist_ok=True)
        for name, text in patterns(kind).items():
            with open(os.path.join(folder(kind), name), 'w') as out:
                out.write(text)


if __name__ == '__main__':
    generatePatterns()
