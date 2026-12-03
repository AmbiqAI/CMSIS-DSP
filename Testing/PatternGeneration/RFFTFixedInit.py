# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the TransformRFFTFixedQ15 and TransformRFFTFixedQ31 suites: the per-size initialisers
arm_rfft_init_{32..8192}_q15/_q31 (AMBIQ_PATCHES.md #7) against the generic arm_rfft_init_q15/_q31.

Run from anywhere: python Testing/PatternGeneration/RFFTFixedInit.py

Init rows are (fftLenReal, ifftFlagR, bitReverseFlagR); the reference is what the per-size instance must hold, with
FNV-1a checksums of the master tables (Scripts/genFixedRFFTTwiddleCoefs.read_master) read at the generic stride.
Transform rows are (fftLenReal, ifftFlagR, bitReverseFlagR, input set) with an all-zero mismatch reference. Input
sets are seeded: random full range, small values, and extremes (full-scale negative, full-scale positive, zero).
All of it is exact.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'Scripts'))
from genFixedRFFTTwiddleCoefs import LENGTHS, read_master  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Transform')
POOL = 8194  # The inverse transform of the largest size reads fftLenReal + 2 values.
SEED = 18
BITS = {'q15': 16, 'q31': 32}


def fnv1a(values):
    h = 2166136261
    for v in values:
        h = ((h ^ v) * 16777619) & 0xFFFFFFFF
    return h


def pattern(values, bits, signed):
    """The text of a pattern file of 16-bit ('H') or 32-bit ('W') words."""
    lo, hi = (-(1 << (bits - 1)), 1 << (bits - 1)) if signed else (0, 1 << bits)
    out = ['H' if bits == 16 else 'W', str(len(values))]
    for v in map(int, values):
        assert lo <= v < hi, 'a pattern value is out of range'
        out += ['// %d' % v, '0x%0*X' % (bits // 4, v & ((1 << bits) - 1))]
    return '\n'.join(out) + '\n'


def input_sets(rng, bits):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    small = 64 if bits == 16 else 1 << 12
    return [rng.integers(lo, hi, size=POOL, endpoint=True),
            rng.integers(-small, small, size=POOL, endpoint=True),
            rng.choice(np.array([lo, hi, 0], dtype=np.int64), size=POOL)]


def patterns(kind, rng):
    """{file name: text} for one suite's pattern files."""
    bits = BITS[kind]
    a = [int(v, 16) for v in read_master(f'realCoefA{kind.upper()}', f'{kind}_t')]
    b = [int(v, 16) for v in read_master(f'realCoefB{kind.upper()}', f'{kind}_t')]
    init_cfg, init_ref, cfg, ref = [], [], [], []
    for n in LENGTHS:
        modifier = 8192 // n
        index = [(i & ~1) * modifier + (i & 1) for i in range(n)]
        for ifft in (0, 1):
            for bitrev in (0, 1):
                init_cfg += [n, ifft, bitrev]
                init_ref += [0, n, ifft, bitrev, 1, modifier, 0, 0, 0,
                             fnv1a(a[i] for i in index), fnv1a(b[i] for i in index)]
                for s in range(3):
                    cfg += [n, ifft, bitrev, s]
                    ref += [0, 0, 0]
    inputs = np.concatenate(input_sets(rng, bits))
    init_ref = [v - (1 << 32) if v >= 1 << 31 else v for v in init_ref]
    return {'InitConfigs1_u32.txt': pattern(init_cfg, 32, False),
            'InitRefs1_s32.txt': pattern(init_ref, 32, True),
            'Configs1_u32.txt': pattern(cfg, 32, False),
            'Refs1_s32.txt': pattern(ref, 32, True),
            f'Inputs1_{kind}.txt': pattern(inputs, bits, True)}


def generatePatterns():
    rng = np.random.default_rng(SEED)
    for kind in ('q15', 'q31'):
        folder = os.path.join(FOLDER, f'TransformRFFTFixed{kind.upper()}')
        os.makedirs(folder, exist_ok=True)
        for name, text in patterns(kind, rng).items():
            with open(os.path.join(folder, name), 'w') as f:
                f.write(text)


if __name__ == '__main__':
    generatePatterns()
