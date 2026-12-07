# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generate references for the fast and scratch-buffer fixed-point filtering kernels."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "..", "Patterns", "DSP", "Filtering", "EXACT", "FilterFastOpt")
LENGTHS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33)
CONV_LENGTHS = LENGTHS[1:]
FIR_TAPS_Q15 = (4, 6, 8, 10, 16, 18, 32)
FIR_TAPS_Q31 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33)


EXACT_SETS = (0, 80)


def partial_windows(full):
    """(firstIndex, numPoints) of the exact partial convolution: the first three, middle and last two firstIndex
    values, each with one point and with the rest of the result."""
    windows = []
    for first in sorted({f for f in (0, 1, 2, full // 2, full - 2, full - 1) if 0 <= f < full}):
        windows.extend((first, n) for n in sorted({1, full - first}))
    return windows


def signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def sat(value, bits):
    return min((1 << (bits - 1)) - 1, max(-(1 << (bits - 1)), value))


def pattern(values, kind):
    bits, code = {"q7": (8, "B"), "q15": (16, "H"), "q31": (32, "W"), "u32": (32, "W")}[kind]
    if kind == "u32":
        body = "".join(f"// {v}\n0x{v:08X}\n" for v in values)
    else:
        body = "".join(f"// {v}\n0x{v & ((1 << bits) - 1):0{bits // 4}X}\n" for v in values)
    return f"{code}\n{len(values)}\n{body}"


def conv(a, b, mode, bits):
    result = []
    for k in range(len(a) + len(b) - 1):
        acc = 0
        for i, x in enumerate(a):
            j = k - i
            if 0 <= j < len(b):
                product = x * b[j]
                if mode == "fast31":
                    # The fast Q31 kernels keep each product's high word before the next addition.
                    acc = signed(acc + (product >> 32), 32)
                elif mode == "fast15":
                    # The fast Q15 kernels accumulate full 2.30 products in a wrapping Q31 accumulator.
                    acc = signed(acc + product, 32)
                else:
                    acc += product
        if mode == "fast31":
            result.append(signed(acc << 1, 32))
        else:
            result.append(sat(acc >> bits, 16 if bits == 15 else 8))
    return result


def correlate(a, b, mode, shift, out_bits):
    if len(a) >= len(b):
        result = [0] * (len(a) - len(b)) + conv(a, b[::-1], mode, shift)
    else:
        result = (conv(b, a[::-1], mode, shift)[::-1] +
                  [0] * (len(b) - len(a)))
    return [sat(v, out_bits) for v in result]


def fir_call(samples, history, coefs, mode, bits):
    out = []
    for sample in samples:
        window = history + [sample]
        acc = 0
        for x, c in zip(window, coefs):
            if mode.startswith("fast31"):
                product = x * c
                acc = signed(acc + ((product + (1 << 31)) >> 32 if mode == "fast31r" else product >> 32), 32)
            elif mode == "fast15":
                acc = signed(acc + x * c, 32)
            else:
                acc += x * c
        out.append(sat(acc >> bits, 16) if bits == 15 else signed(acc << 1, 32))
        history = window[1:]
    return out, history


def decimate_call(samples, history, coefs, factor, mode, bits):
    state = history + samples
    out = []
    for i in range(0, len(samples), factor):
        acc = 0
        for x, c in zip(state[i:i + len(coefs)], coefs):
            if mode == "fast31":
                acc = signed(acc + ((x * c) >> 32), 32)
            else:
                acc = signed(acc + x * c, 32)
        out.append(sat(acc >> 15, 16) if bits == 15 else signed(acc << 1, 32))
    return out, state[-(len(coefs) - 1):] if len(coefs) > 1 else []


def biquad_call(samples, state, coefs, mode, bits):
    if bits == 15:
        b0, _zero, b1, b2, a1, a2 = coefs
    else:
        b0, b1, b2, a1, a2 = coefs
    x1, x2, y1, y2 = state
    out = []
    for x in samples:
        terms = ((b0, x), (b1, x1), (b2, x2), (a1, y1), (a2, y2))
        acc = 0
        for c, v in terms:
            product = ((c * v + (1 << 31)) >> 32 if mode == "fast31r" else (c * v) >> 32
                       if mode == "fast31" else c * v)
            acc = signed(acc + product, 32)
        y = sat(acc >> 15, 16) if bits == 15 else signed(acc << 1, 32)
        out.append(y)
        x2, x1, y2, y1 = x1, x, y1, y
    return out, [x1, x2, y1, y2]


def build():
    rng = np.random.default_rng(20261203)
    q15 = [int(x) for x in rng.integers(-1000, 1001, 73)]
    q15 += [int(x) for x in rng.integers(-700, 701, 132)]
    q15 += [9000] * 4 + [-9000] * 4 + [-32768, -32768]  # Four taps of 32767 saturate both ways.

    q31 = [int(x) for x in rng.integers(-(1 << 24), 1 << 24, 73)]
    q31 += [int(x) for x in rng.integers(-(1 << 23), 1 << 23, 132)]
    q31 += [(1 << 29)] * 8

    q7 = [int(x) for x in rng.integers(-12, 13, 73)] + [-128, -128]
    coefs15 = [int(x) for x in rng.integers(-300, 301, 33)] + [32767] * 33
    coefs31 = [int(x) for x in rng.integers(-(1 << 24), 1 << 24, 33)] + [(1 << 31) - 1] * 33
    biquad15 = [8192, 0, 4096, -2048, 1024, -512]
    biquad31 = [1 << 28, 1 << 27, -(1 << 25), 1 << 24, -(1 << 23)]

    pairs = []
    for n in CONV_LENGTHS:
        pairs.extend(((n, n), (n, 5), (5, n)))
    refs = {}

    def pair_refs(a, b, mode, shift, edge=None):
        values = []
        for na, nb in pairs:
            values.extend(conv(a[:na], b[:nb], mode, shift))
        if edge:
            values.extend(conv([edge[0]], [edge[1]], "precise", shift))
        return values

    refs["ConvFastQ15"] = pair_refs(q15[:33], q15[40:73], "fast15", 15)
    refs["ConvFastOptQ15"] = pair_refs(q15[:33], q15[40:73], "fast15", 15)
    refs["ConvOptQ15"] = pair_refs(q15[:33], q15[40:73], "precise", 15, (-32768, -32768))
    refs["ConvFastQ31"] = pair_refs(q31[:33], q31[40:73], "fast31", 31)
    refs["ConvOptQ7"] = pair_refs(q7[:33], q7[40:73], "precise", 7, (-128, -128))
    refs["CorrelateFastQ15"] = []
    refs["CorrelateFastOptQ15"] = []
    refs["CorrelateOptQ15"] = []
    refs["CorrelateFastQ31"] = []
    refs["CorrelateOptQ7"] = []
    for na, nb in pairs:
        refs["CorrelateFastQ15"].extend(correlate(q15[:na], q15[40:40 + nb], "fast15", 15, 16))
        refs["CorrelateFastOptQ15"].extend(correlate(q15[:na], q15[40:40 + nb], "fast15", 15, 16))
        refs["CorrelateOptQ15"].extend(correlate(q15[:na], q15[40:40 + nb], "precise", 15, 16))
        refs["CorrelateFastQ31"].extend(correlate(q31[:na], q31[40:40 + nb], "fast31", 31, 32))
        refs["CorrelateOptQ7"].extend(correlate(q7[:na], q7[40:40 + nb], "precise", 7, 8))
    refs["CorrelateOptQ15"].extend(correlate([-32768], [-32768], "precise", 15, 16))
    refs["CorrelateOptQ7"].extend(correlate([-128], [-128], "precise", 7, 8))

    for kind, inputs, coefs, taps_list, mode, bits in (
            ("Q15", q15, coefs15, FIR_TAPS_Q15, "fast15", 15),
            ("Q31", q31, coefs31, FIR_TAPS_Q31, "fast31r", 31)):
        values = []
        for taps in taps_list:
            for n in LENGTHS:
                history = [0] * (taps - 1)
                first, history = fir_call(inputs[80:80 + n], history, coefs[:taps], mode, bits)
                second, history = fir_call(inputs[80 + n:80 + 2 * n], history, coefs[:taps], mode, bits)
                values.extend(first + second)
        edge, history = fir_call(inputs[205:209], [0] * 3, coefs[33:37], mode, bits)
        tail, _ = fir_call(inputs[209:213], history, coefs[33:37], mode, bits)
        values.extend(edge + tail)
        refs["FirFast" + kind] = values

    for kind, inputs, coefs, taps_list, mode, bits in (
            ("Q15", q15, coefs15, FIR_TAPS_Q15, "fast15", 15),
            ("Q31", q31, coefs31, FIR_TAPS_Q31, "fast31", 31)):
        values = []
        for taps in taps_list:
            for n in LENGTHS:
                factor = 2
                block = factor * n
                history = [0] * (taps - 1)
                first, history = decimate_call(inputs[80:80 + block], history, coefs[:taps], factor, mode, bits)
                second, history = decimate_call(inputs[80 + block:80 + 2 * block], history, coefs[:taps],
                                                factor, mode, bits)
                values.extend(first + second)
        edge, history = decimate_call(inputs[205:209], [0] * 3, coefs[33:37], 1, mode, bits)
        tail, _ = decimate_call(inputs[209:213], history, coefs[33:37], 1, mode, bits)
        values.extend(edge + tail)
        refs["DecimateFast" + kind] = values

    for kind, inputs, coefs, mode, bits in (
            ("Q15", q15, biquad15, "fast15", 15),
            ("Q31", q31, biquad31, "fast31r", 31)):
        values = []
        for n in LENGTHS:
            state = [0, 0, 0, 0]
            first, state = biquad_call(inputs[80:80 + n], state, coefs, mode, bits)
            second, state = biquad_call(inputs[80 + n:80 + 2 * n], state, coefs, mode, bits)
            values.extend(first + second + state)
        refs["BiquadFast" + kind] = values

    # Exact Q15 convolution and correlation: full-range inputs, and -1 against -32767 (one below half an LSB per
    # product), each set as A at 0 and B at 40.
    exact_rng = np.random.default_rng(20261208)
    exact15 = [int(x) for x in exact_rng.integers(-32768, 32768, 80)] + [-1] * 40 + [-32767] * 40
    refs["ConvQ15"], refs["CorrelateQ15"], refs["ConvPartialQ15"] = [], [], []
    for base in EXACT_SETS:
        a, b = exact15[base:base + 40], exact15[base + 40:base + 80]
        for na, nb in pairs:
            full = conv(a[:na], b[:nb], "precise", 15)
            refs["ConvQ15"].extend(full)
            refs["CorrelateQ15"].extend(correlate(a[:na], b[:nb], "precise", 15, 16))
            for first, n in partial_windows(na + nb - 1):
                refs["ConvPartialQ15"].extend(full[first:first + n])

    data = {
        "InputsExactQ15.txt": pattern(exact15, "q15"),
        "InputsQ15.txt": pattern(q15, "q15"),
        "InputsQ31.txt": pattern(q31, "q31"),
        "InputsQ7.txt": pattern(q7, "q7"),
        "CoefsQ15.txt": pattern(coefs15, "q15"),
        "CoefsQ31.txt": pattern(coefs31, "q31"),
        "BiquadCoefsQ15.txt": pattern(biquad15, "q15"),
        "BiquadCoefsQ31.txt": pattern(biquad31, "q31"),
        "Pairs_u32.txt": pattern([v for pair in pairs for v in pair], "u32"),
    }
    for name, values in refs.items():
        kind = "q7" if name.endswith("Q7") else "q31" if name.endswith("Q31") else "q15"
        data[name + "Refs_" + kind + ".txt"] = pattern(values, kind)
    return data


def generatePatterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, text in build().items():
        with open(os.path.join(FOLDER, name), "w") as output:
            output.write(text)


if __name__ == "__main__":
    generatePatterns()
