# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Inputs for the per-size MFCC initializer suites.

Run from anywhere: python Testing/PatternGeneration/MFCCInit.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "..", "Patterns", "DSP", "Transform")
LENGTHS = (32, 64, 128, 256, 512, 1024, 2048, 4096)
FORMATS = {
    "f16": ("H", 4),
    "f32": ("W", 8),
    "q15": ("H", 4),
    "q31": ("W", 8),
}


def render(kind, values):
    letter, digits = FORMATS[kind]
    lines = [letter, str(len(values))]
    for value in values:
        lines += [f"// {value}", f"0x{int(value) & (16 ** digits - 1):0{digits}X}"]
    return "\n".join(lines) + "\n"


def patterns():
    count = sum(LENGTHS)
    rng = np.random.default_rng(20261203)
    files = {}
    for kind in FORMATS:
        if kind == "f32":
            values = rng.uniform(-0.2, 0.2, count).astype(np.float32)
            bits = values.view(np.uint32)
            comments = [repr(float(v)) for v in values]
            files[kind] = render(kind, bits)
        elif kind == "f16":
            values = rng.uniform(-0.2, 0.2, count).astype(np.float16)
            files[kind] = render(kind, values.view(np.uint16))
        elif kind == "q15":
            values = rng.integers(-(1 << 13), 1 << 13, count, dtype=np.int16)
            files[kind] = render(kind, values)
        else:
            values = rng.integers(-(1 << 29), 1 << 29, count, dtype=np.int32)
            files[kind] = render(kind, values)
    return files


def generate_patterns():
    for kind, contents in patterns().items():
        folder = os.path.join(FOLDER, f"MFCCInit{kind.upper()}")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"Inputs1_{kind}.txt")
        with open(path, "w") as out:
            out.write(contents)


if __name__ == "__main__":
    generate_patterns()
