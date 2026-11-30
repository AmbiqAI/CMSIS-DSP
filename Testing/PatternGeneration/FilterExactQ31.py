# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the FilterExactQ31 suite: arm_fir_q31, arm_fir_interpolate_q31 and arm_biquad_cascade_df1_q31
compared bit for bit with their scalar paths.

Run from Testing/: python PatternGeneration/FilterExactQ31.py

The references are the scalar paths' arithmetic in Python integers, the model of
Regression/run_mve_q31_filter_exact.py: each 2.62 product is added exactly into a 64-bit accumulator that wraps,
the sum is shifted right by 31 (31 - postShift for the biquad) and the (q31_t) cast keeps its low 32 bits. Every
case makes two calls on one instance, so the references cover the state carried between calls.

The configurations reach every Helium branch: each specialised FIR tap range (1-4 ... 29-32) and the generic
loop (over 32 taps, or 29-32 taps with a blockSize under 32 or not a multiple of 4) with each remainder; the
interpolator with L % 4 = 0..3 and phaseLength % 4 = 0..3; the biquad with blockSize % 4 = 0..3 and up to three
stages.
"""
import os
import random

import Tools

INT_MIN, INT_MAX = -2**31, 2**31 - 1
POOL, CPOOL = 160, 96
EDGES = [INT_MIN, INT_MAX, INT_MIN + 1, INT_MAX - 1, -1, 0, 1, 0x40000000, -0x40000000, 0x7F, -0x80]
# Products that leave bits 0-30 of the sum next to a carry into bit 31, where rounding the running sum at bit 8
# (vrmlaldavh) changes the result: 1 * 0x7FFFFF80 is 0 after >> 31, but 1 after rounding.
BOUNDARY = [1, -1, 2, -2, 3, 0x7FFFFF80, INT_MAX, -0x7FFFFF80, INT_MIN, 0x40000000, 0x00800000, 0x7F, 0x80, 0xFF,
            0x3FFFFFC0, -0x3FFFFFC0, 0x01000001, 0x00FFFFFF]

FIR_SHORT_TAPS = (1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28)
FIR_SHORT_SIZES = (1, 2, 3, 4, 5, 7, 8)
# 29-32 taps take arm_fir_q31_29_32_mve only when blockSize >= 32 and blockSize % 4 == 0; the other sizes and
# every count over 32 take the generic loop and its remainders.
FIR_LONG_TAPS = (29, 30, 31, 32, 33, 36, 40)
FIR_LONG_SIZES = (1, 3, 8, 31, 32, 33, 34, 35, 36, 40)
INT_FACTORS = (1, 2, 3, 4, 5, 6, 7, 8)
INT_PHASES = (1, 2, 3, 4, 5, 7, 8, 9)
INT_SIZES = (1, 3)
# The Helium biquad needs blockSize >= 2: (blockSize - 2) >> 2 wraps at 1.
BIQ_STAGES = (1, 2, 3)
BIQ_SHIFTS = (0, 1, 3)
BIQ_SIZES = (2, 3, 4, 5, 6, 7, 8, 9, 17, 33)

FOLDER = os.path.join("Patterns", "DSP", "Filtering", "EXACT", "FilterExactQ31")


def wrap(value, bits):
    return (value + 2**(bits - 1)) % 2**bits - 2**(bits - 1)


def narrow(acc, shift):
    return wrap(wrap(acc, 64) >> shift, 32)


def pools():
    rng = random.Random(31)
    x, c = [], []
    for mode in ('full', 'boundary'):
        for pool, size in ((x, POOL), (c, CPOOL)):
            if mode == 'full':
                values = [rng.randint(INT_MIN, INT_MAX) for _ in range(size)]
                for i, e in enumerate(EDGES):
                    values[(i * 7 + len(pool)) % size] = e
            else:
                values = [rng.choice(BOUNDARY) for _ in range(size)]
            pool.extend(values)
    return x, c


def fir(c, x, taps, n):
    z = [0] * (taps - 1) + x[:2 * n]
    return [narrow(sum(c[i] * z[k + i] for i in range(taps)), 31) for k in range(2 * n)]


def interpolate(c, x, factor, phases, n):
    z = [0] * (phases - 1) + x[:2 * n]
    return [narrow(sum(z[k + t] * c[factor - 1 - j + t * factor] for t in range(phases)), 31)
            for k in range(2 * n) for j in range(factor)]


def biquad(c, x, stages, post_shift, n):
    signal = x[:2 * n]
    for s in range(stages):
        b0, b1, b2, a1, a2 = c[5 * s:5 * s + 5]
        x1 = x2 = y1 = y2 = 0
        out = []
        for v in signal:
            y = narrow(b0 * v + b1 * x1 + b2 * x2 + a1 * y1 + a2 * y2, 31 - post_shift)
            out.append(y)
            x2, x1, y2, y1 = x1, v, y1, y
        signal = out
    return signal


def cases(x, c):
    """{kernel: (config rows, reference outputs)}, each case once per input pool."""
    fir_rows, fir_refs, int_rows, int_refs, biq_rows, biq_refs = [], [], [], [], [], []
    for base in (0, 1):
        xb, cb = base * POOL, base * CPOOL
        k = 0

        def offsets():
            nonlocal k
            k += 1
            return xb + (k * 7) % 41, cb + (k * 3) % 13

        for taps_list, sizes in ((FIR_SHORT_TAPS, FIR_SHORT_SIZES), (FIR_LONG_TAPS, FIR_LONG_SIZES)):
            for taps in taps_list:
                for n in sizes:
                    xo, co = offsets()
                    fir_rows.append((taps, n, xo, co))
                    fir_refs.extend(fir(c[co:], x[xo:], taps, n))
        for factor in INT_FACTORS:
            for phases in INT_PHASES:
                for n in INT_SIZES:
                    xo, co = offsets()
                    int_rows.append((factor, phases, n, xo, co))
                    int_refs.extend(interpolate(c[co:], x[xo:], factor, phases, n))
        for stages in BIQ_STAGES:
            for shift in BIQ_SHIFTS:
                for n in BIQ_SIZES:
                    xo, co = offsets()
                    biq_rows.append((stages, shift, n, xo, co))
                    biq_refs.extend(biquad(c[co:], x[xo:], stages, shift, n))
    return {'Fir': (fir_rows, fir_refs), 'Interp': (int_rows, int_refs), 'Biquad': (biq_rows, biq_refs)}


def write(name, values, kind):
    fmt = Tools.s32 if kind == 'q31' else Tools.u32
    with open(os.path.join(FOLDER, f"{name}1_{kind}.txt"), "w") as f:
        f.write("W\n%d\n" % len(values))
        for v in values:
            f.write("// %d\n%s\n" % (v, fmt(v)))


def generatePatterns():
    Tools.createMissingDir(FOLDER)
    x, c = pools()
    write("Inputs", x, 'q31')
    write("Coefs", c, 'q31')
    for name, (rows, refs) in cases(x, c).items():
        write(name + "Configs", [v for row in rows for v in row], 'u32')
        write(name + "Refs", refs, 'q31')


if __name__ == '__main__':
    generatePatterns()
