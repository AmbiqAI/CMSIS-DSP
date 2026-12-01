# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the FirExactQ15 and FirExactQ7 suites: arm_fir_q15 and arm_fir_q7 compared bit for bit with
their plain C paths.

Run from Testing/: python PatternGeneration/FirExactQ15Q7.py

The references and the input pools are those of Regression/run_mve_fir_q15_q7_exact.py: the exact sum of the
numTaps products in Python integers, shifted right by 15 (Q15) or 7 (Q7) and saturated. Every case makes two
calls on one instance, so the references cover the state carried between calls.

The configurations reach every Helium branch: each specialised tap range (1-8 ... 25-32 for Q15, 1-16 ... 49-64
for Q7) and the general loop (over 32 or 64 taps) with each blockSize % 4, a full and a partial last coefficient
vector, and block sizes on both sides of a vector. The Q15 tap counts are even: arm_fir_init_q15 refuses an odd
one when ARM_MATH_LOOPUNROLL is defined.
"""
import os
import sys

import Tools

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Regression"))
import run_mve_fir_q15_q7_exact as firq  # noqa: E402

TAPS = ((2, 4, 6, 8, 10, 16, 18, 24, 26, 32, 34, 38, 40, 42, 48, 50, 64, 66, 80, 82),
        (1, 2, 3, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 66, 79, 80, 81, 96, 97, 112, 113, 128, 130, 146))
SIZES = (1, 2, 3, 4, 5, 7, 8, 9, 16, 33, 35)


def cases(kernel, x, c):
    """(config rows of numTaps, blockSize, input offset, coefficient offset; reference outputs)."""
    rows, refs = [], []
    k = 0
    for mode in range(len(firq.MODES)):
        for taps in TAPS[kernel]:
            for n in SIZES:
                k += 1
                xo, co = (k * 7) % firq.X_OFFSETS, (k * 3) % firq.C_OFFSETS
                rows.append((taps, n, (mode == 2) * firq.XPOOL + xo, mode * firq.CPOOL + co))
                refs.extend(firq.fir(kernel, c[mode][co:], x[mode == 2][xo:], taps, n))
    return rows, refs


def write(folder, name, values, kind):
    letter, fmt = {'q15': ('H', Tools.s16), 'q7': ('B', Tools.s8), 'u32': ('W', Tools.u32)}[kind]
    with open(os.path.join(folder, f"{name}1_{kind}.txt"), "w") as f:
        f.write("%s\n%d\n" % (letter, len(values)))
        for v in values:
            f.write("// %d\n%s\n" % (v, fmt(v)))


def generatePatterns():
    for kernel, kind in enumerate(('q15', 'q7')):
        folder = os.path.join("Patterns", "DSP", "Filtering", "EXACT", "FirExact" + kind.upper())
        Tools.createMissingDir(folder)
        x, c = firq.pools(kernel)
        write(folder, "Inputs", [v for pool in x for v in pool], kind)
        write(folder, "Coefs", [v for pool in c for v in pool], kind)
        rows, refs = cases(kernel, x, c)
        write(folder, "FirConfigs", [v for row in rows for v in row], 'u32')
        write(folder, "FirRefs", refs, kind)


if __name__ == '__main__':
    generatePatterns()
