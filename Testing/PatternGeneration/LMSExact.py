# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic LMS and NLMS references, generated from the sample update equations."""
from pathlib import Path
import re
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "Testing/Patterns/DSP/Filtering/EXACT"
BLOCKS = ((1, 4, 9), (3, 5, 7), (8, 1, 1))


def signed(x, bits):
    x &= (1 << bits) - 1
    return x - (1 << bits) if x & (1 << (bits - 1)) else x


def sat(x, bits):
    return min((1 << (bits - 1)) - 1, max(-(1 << (bits - 1)), x))


def table(bits):
    text = (ROOT / "Source/CommonTables/arm_common_tables.c").read_text()
    body = re.search(r"armRecipTableQ%d\[64\].*?=\s*\{(.*?)\}" % (bits - 1), text, re.S).group(1)
    return [int(v, 16) for v in re.findall(r"0x[0-9A-Fa-f]+", body)]


def reciprocal(value, bits, entries):
    shift = bits - 1 - abs(value).bit_length()
    value = signed(value << shift, bits)
    out = entries[(value >> (bits - 8)) & 63]
    for _ in range(2):
        t = ((1 << (bits - 1)) - 1) - ((value * out) >> (bits - 1))
        out = (out * t) >> (bits - 2)
        out = signed(out, bits) if bits == 16 else sat(out, bits)
    return out, shift + 1


def fixed(x, desired, coef, mu, shift, normal, bits, entries, blocks):
    taps = len(coef)
    state = [0] * (taps - 1)
    energy = x0 = 0
    result = []
    start = 0
    for n in blocks:
        ys, es = [], []
        for sample, d in zip(x[start:start + n], desired[start:start + n]):
            window = state + [sample]
            acc = signed(sum(a * b for a, b in zip(window, coef)), 64)
            y = signed(acc >> (bits - 1 - shift), 32)
            if bits == 16:
                y = sat(y, 16)
            else:
                assert -(1 << 31) <= d - y < (1 << 31)
            e = signed(d - y, bits)
            if normal:
                if bits == 16:
                    energy = sat(energy - ((x0 * x0) >> 15) + ((sample * sample) >> 15), 16)
                else:
                    energy = sat(((energy << 32) - 2 * x0 * x0) >> 32, 32)
                    energy = sat(((energy << 32) + 2 * sample * sample) >> 32, 32)
                argument = signed(energy + (5 if bits == 16 else 256), bits)
                inv, exponent = reciprocal(argument, bits, entries)
                alpha = signed((e * mu) >> (bits - 1), bits)
                w = sat((alpha * inv) >> (bits - 1 - exponent), bits)
                x0 = window[0]
            else:
                w = signed((e * mu) >> (bits - 1), bits)
            for i, sample0 in enumerate(window):
                delta = (w * sample0) >> (bits - 1 if bits == 16 else 32)
                coef[i] = sat(coef[i] + (delta if bits == 16 else 2 * delta), bits)
            state = window[1:]
            ys.append(y)
            es.append(e)
        result.extend(ys + es + coef)
        start += n
    return result


def floating(x, desired, coef, mu, normal, blocks):
    state = [0.0] * (len(coef) - 1)
    energy = x0 = 0.0
    result = []
    error = [0.0] * len(coef)
    u = 2 ** -24
    start = 0
    for n in blocks:
        ys, es = [], []
        for sample, d in zip(x[start:start + n], desired[start:start + n]):
            window = state + [sample]
            energy += sample * sample - x0 * x0
            y = sum(a * b for a, b in zip(window, coef))
            e = d - y
            w = mu * e / (energy + float(np.float32(0.000000119209289))) if normal else mu * e
            gamma = (2 * len(coef) + 1) * u / (1 - (2 * len(coef) + 1) * u)
            dy = sum(abs(a) * b for a, b in zip(window, error))
            dy += gamma * sum(abs(a) * (abs(b) + err) for a, b, err in zip(window, coef, error))
            de = dy + u * (abs(e) + dy)
            denom = energy + float(np.float32(0.000000119209289)) if normal else 1.0
            dw = mu * de / denom + 4 * u * (abs(w) + mu * de / denom)
            error = [err + abs(a) * dw + 2 * u * (abs(c) + err + abs(a) * (abs(w) + dw))
                     for a, c, err in zip(window, coef, error)]
            coef = [c + w * a for c, a in zip(coef, window)]
            assert max([dy, de, *error]) + u * max([abs(y), abs(e), *map(abs, coef)]) < 5e-5
            x0 = window[0]
            state = window[1:]
            ys.append(y)
            es.append(e)
        result.extend(ys + es + coef)
        start += n
    return result


def write(path, values, kind):
    width = 16 if kind == "q15" else 32
    def word(v):
        if kind == "f32":
            return struct.unpack("<I", struct.pack("<f", v))[0]
        return int(v) & ((1 << width) - 1)
    text = ("H" if width == 16 else "W") + "\n%d\n" % len(values)
    text += "".join("// %s\n0x%0*X\n" % (v, width // 4, word(v)) for v in values)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def main():
    for kind, bits in (("f32", 0), ("q15", 16), ("q31", 32)):
        rng = np.random.default_rng(81452)
        inputs, desired, initial, configs = [], [], [], []
        refs = [[], []]
        entries = table(bits) if bits else None
        scale = 1 << (bits - 1) if bits else 1
        cases = [(taps, shift, 0, blocks) for taps in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17)
                 for shift in ((0,) if not bits else (0, 1)) for blocks in BLOCKS]
        cases += [(1, 0, 2, BLOCKS[0])]
        if bits:
            cases += [(1, shift, edge, BLOCKS[0]) for shift in (0, 1) for edge in (-1, 1)]
        for taps, shift, edge, blocks in cases:
            length = sum(blocks)
            x = rng.integers(-8, 9, size=length).tolist()
            x[0] = 8
            d = rng.integers(-5, 6, size=length).tolist()
            c = rng.integers(-3, 4, size=taps).tolist()
            x = [v * scale / 32 for v in x]
            d = [v * scale / 32 for v in d]
            c = [v * scale / 64 for v in c]
            if abs(edge) == 1:
                x = [scale * (3 if shift else 1) / 4] * length
                d = [0 if bits == 32 and shift else edge * scale * 15 / 16] * length
                c = [scale - 1 if edge > 0 else -scale]
            elif edge == 2:
                x = [0] * length
            if bits:
                x, d, c = [int(v) for v in x], [int(v) for v in d], [int(v) for v in c]
            configs.extend((taps, shift, len(inputs), len(initial), *blocks))
            inputs.extend(x)
            desired.extend(d)
            initial.extend(c)
            for normal in (0, 1):
                if bits:
                    refs[normal].extend(fixed(x, d, c.copy(), scale // 64, shift, normal, bits, entries, blocks))
                else:
                    refs[normal].extend(floating(x, d, c.copy(), 1 / 64, normal, blocks))
        folder = FOLDER / ("LMS" + kind.upper())
        for name, values, typ in (("Inputs", inputs, kind), ("Desired", desired, kind),
                                  ("Coefs", initial, kind), ("Configs", configs, "u32"),
                                  ("Refs", refs[0], kind), ("NormRefs", refs[1], kind),
                                  ("Zero", [0], kind)):
            write(folder / (name + "1_" + typ + ".txt"), values, typ)


if __name__ == "__main__":
    main()
