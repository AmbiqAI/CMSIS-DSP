# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for sparse FIR processing: three calls per instance at each tested block size, with four taps and with
one (the first coefficient at the third delay)."""
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "..", "Patterns", "DSP", "Filtering", "SparseFIR")
BLOCK_SIZES = tuple(range(1, 10)) + (31, 32, 33)
CALLS = 3
DELAYS = (0, 1, 7, 30)
ONE_TAP_DELAY = DELAYS[2]
MAX_DELAY = max(DELAYS)
SEED = 20261203


def bits32(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def render(values, kind, comments=None):
    letter, digits = {"f32": ("W", 8), "q31": ("W", 8), "q15": ("H", 4), "q7": ("B", 2),
                      "u32": ("W", 8), "s32": ("W", 8)}[kind]
    lines = [letter, str(len(values))]
    for index, value in enumerate(values):
        comment = comments[index] if comments else str(value)
        if kind == "f32":
            value = bits32(value)
        lines.extend((f"// {comment}", f"0x{int(value) & (16 ** digits - 1):0{digits}X}"))
    return "\n".join(lines) + "\n"


def input_stream(rng, size, kind):
    if kind == "f32":
        return rng.integers(-20, 21, size=size).astype(np.float64) / 128.0
    bounds = {"q31": 1 << 25, "q15": 12000, "q7": 48}[kind]
    values = rng.integers(-bounds, bounds + 1, size=size, dtype=np.int64)
    maximum, minimum = {"q31": (2**31 - 1, -(2**31)),
                        "q15": (2**15 - 1, -(2**15)),
                        "q7": (2**7 - 1, -(2**7))}[kind]
    values[:min(size, 45)] = maximum
    values[65:] = minimum
    return values.tolist()


def fixed_references(values, coefficients, kind):
    refs = []
    for index in range(len(values)):
        acc = 0
        for coefficient, delay in zip(coefficients, DELAYS):
            sample_index = index - delay
            sample = values[sample_index] if sample_index >= 0 else 0
            product = sample * coefficient
            if kind == "q31":
                product >>= 32
            acc = ((acc + product + 2**31) % 2**32) - 2**31
        if kind == "q31":
            # Convert the wrapped 2.30 accumulator to 1.31.
            refs.append(((acc << 1) + 2**31) % 2**32 - 2**31)
        else:
            shift, low, high = (15, -(2**15), 2**15 - 1) if kind == "q15" else (7, -(2**7), 2**7 - 1)
            refs.append(max(low, min(high, acc >> shift)))
    return refs


def one_tap_references(inputs, configs, kind, coefficient):
    refs = []
    for block_size, offset in zip(configs[0::2], configs[1::2]):
        stream = inputs[offset:offset + CALLS * block_size]
        for index in range(len(stream)):
            sample = stream[index - ONE_TAP_DELAY] if index >= ONE_TAP_DELAY else 0
            if kind == "f32":
                product = float(np.float32(sample * coefficient))
                assert product == sample * coefficient
                refs.append(product)
            elif kind == "q31":
                refs.append((((sample * coefficient) >> 32 << 1) + 2**31) % 2**32 - 2**31)
            else:
                shift, low, high = (15, -(2**15), 2**15 - 1) if kind == "q15" else (7, -(2**7), 2**7 - 1)
                refs.append(max(low, min(high, (sample * coefficient) >> shift)))
    return refs


def cases(kind, rng, coefficients):
    inputs, refs, configs = [], [], []
    for block_size in BLOCK_SIZES:
        stream_size = CALLS * block_size
        stream = input_stream(rng, stream_size, kind)
        offset = len(inputs)
        inputs.extend(stream)
        configs.extend((block_size, offset))
        if kind == "f32":
            history = np.zeros(MAX_DELAY, dtype=np.float64)
            joined = np.concatenate((history, np.asarray(stream, dtype=np.float64)))
            for index in range(stream_size):
                refs.append(sum(float(joined[MAX_DELAY + index - delay]) * coefficient
                                for coefficient, delay in zip(coefficients, DELAYS)))
        else:
            refs.extend(fixed_references(stream, coefficients, kind))
    return inputs, configs, refs


def patterns():
    rng = np.random.default_rng(SEED)
    result = {
        "TapDelays1_s32.txt": render(DELAYS, "s32"),
        "Configs1_u32.txt": render([], "u32"),
    }
    all_configs = []
    for kind, coefficients in (("f32", (0.75, -0.125, 0.03125, 0.0078125)),
                               ("q31", (0x60000000,) * 4),
                               ("q15", (32767, 32767, 1, 1)),
                               ("q7", (127,) * 4)):
        inputs, configs, refs = cases(kind, rng, coefficients)
        all_configs = configs
        result[f"Inputs1_{kind}.txt"] = render(inputs, kind)
        result[f"Coefs1_{kind}.txt"] = render(coefficients, kind)
        result[f"Refs1_{kind}.txt"] = render(refs, kind)
        result[f"OneTapRefs1_{kind}.txt"] = render(one_tap_references(inputs, configs, kind, coefficients[0]), kind)
    result["Configs1_u32.txt"] = render(all_configs, "u32")
    return result


def generatePatterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, content in patterns().items():
        with open(os.path.join(FOLDER, name), "w") as pattern_file:
            pattern_file.write(content)


if __name__ == "__main__":
    generatePatterns()
