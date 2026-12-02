# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ControllerSinCosF32/Q31 patterns. Run this file from any working directory.

References are float64 NumPy sin/cos of the *stored* inputs: degrees for f32,
theta*pi/2**31 for q31. The second q31 reference models the plain C expression,
including arithmetic right shifts, two's-complement narrowing and saturation.
It reads the committed sine table, not the kernel's outputs. All references are
interleaved (sin, cos). These scalar, void APIs have no length, status or state.
"""
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "Testing" / "Patterns" / "DSP" / "Controller"
Q31_MIN, Q31_MAX = -(1 << 31), (1 << 31) - 1
STEP = 1 << 23  # 512 intervals in one full turn (2**32 angle units).


def signed(value, width):
    return ((int(value) + (1 << (width - 1))) % (1 << width)) - (1 << (width - 1))


def sine_table():
    text = (ROOT / "Source" / "CommonTables" / "arm_common_tables.c").read_text(encoding="utf-8-sig")
    body = re.search(r"const q31_t sinTable_q31\[[^]]+\][^=]*=\s*\{([^}]+)\}", text).group(1)
    words = re.findall(r"(?:\(q31_t\))?\s*(0x[0-9a-fA-F]+|-?\d+)L?", body)
    table = [signed(int(word, 16 if word.startswith("0x") else 10), 32) for word in words]
    assert len(table) == 513
    assert [table[i] for i in (0, 128, 256, 384, 512)] == [0, Q31_MAX, 0, Q31_MIN, 0]
    return table


def interpolate_q31(f1, f2, d1, d2, fract):
    """Each temp assignment is q63; Df and negated table derivatives are q31."""
    dn = 0x1921FB5
    df = signed(f2 - f1, 32)
    temp = signed(dn * (d1 + d2), 64)
    temp = signed(temp - (df << 32), 64)
    temp = signed(fract * (temp >> 31), 64)
    temp = signed(temp + ((3 * df << 31) - (d2 + (d1 << 1)) * dn), 64)
    temp = signed(fract * (temp >> 31), 64)
    temp = signed(temp + d1 * dn, 64)
    temp = signed(fract * (temp >> 31), 64)
    return min(Q31_MAX, max(Q31_MIN, (temp >> 31) + f1))


def model_q31(theta, table):
    index_s = (int(theta) & 0xFFFFFFFF) >> 23
    index_c = (index_s + 128) & 511
    fract = (int(theta) & (STEP - 1)) << 8
    cosine = interpolate_q31(table[index_c], table[index_c + 1],
                             signed(-table[index_s], 32), signed(-table[index_s + 1], 32), fract)
    sine = interpolate_q31(table[index_s], table[index_s + 1],
                           table[index_c], table[index_c + 1], fract)
    return sine, cosine


def inputs():
    rng = np.random.default_rng(0x602)
    # Eight interior samples per table interval plus every node and its adjacent
    # representable inputs. Include +180 even though the nominal range is half-open.
    nodes = np.arange(-256, 257, dtype=np.float32) * np.float32(360 / 512)
    neighbors = np.concatenate((np.nextafter(nodes, np.float32(-np.inf)), nodes,
                                np.nextafter(nodes, np.float32(np.inf))))
    outside = np.array([-1080, -720, -540, -360, 360, 540, 720, 1080], dtype=np.float32)
    outside = np.concatenate((np.nextafter(outside, np.float32(-np.inf)), outside,
                              np.nextafter(outside, np.float32(np.inf))))
    f32 = np.concatenate((np.linspace(-180, 180, 4097, dtype=np.float32), neighbors,
                          rng.uniform(-180, 180, 512).astype(np.float32), outside,
                          np.array([-0.0], dtype=np.float32)))
    nodes_q31 = np.arange(-256, 256, dtype=np.int64) * STEP
    neighbors_q31 = np.concatenate((nodes_q31 - 1, nodes_q31, nodes_q31 + 1))
    neighbors_q31 = neighbors_q31[(neighbors_q31 >= Q31_MIN) & (neighbors_q31 <= Q31_MAX)]
    q31 = np.concatenate((np.arange(4096, dtype=np.int64) * (STEP // 8) + Q31_MIN,
                          neighbors_q31, rng.integers(Q31_MIN, Q31_MAX + 1, 512),
                          [Q31_MIN, Q31_MIN + 1, -1, 0, 1, Q31_MAX - 1, Q31_MAX])).astype(np.int32)
    return f32, q31


def pattern(values, kind):
    dtype, word, digits = {"f32": ("<f4", "W", 8), "f64": ("<f8", "D", 16),
                           "q31": ("<i4", "W", 8)}[kind]
    values = np.asarray(values, dtype=dtype).ravel()
    bits = values.view("<u8" if kind == "f64" else "<u4")
    return f"{word}\n{len(values)}\n" + "".join(
        f"// {value.item()!r}\n0x{int(raw):0{digits}X}\n" for value, raw in zip(values, bits))


def generatePatterns():
    f32, q31 = inputs()
    table = sine_table()
    for kind, angles, radians in (("f32", f32, np.deg2rad(f32.astype(np.float64))),
                                  ("q31", q31, q31.astype(np.float64) * (np.pi / 2**31))):
        folder = FOLDER / f"ControllerSinCos{kind.upper()}"
        folder.mkdir(parents=True, exist_ok=True)
        refs = np.column_stack((np.sin(radians), np.cos(radians)))
        files = {f"Inputs1_{kind}.txt": pattern(angles, kind), "Refs1_f64.txt": pattern(refs, "f64")}
        if kind == "q31":
            files["Exact1_q31.txt"] = pattern([model_q31(x, table) for x in angles], "q31")
        for name, text in files.items():
            (folder / name).write_text(text, encoding="ascii")
        print(f"ControllerSinCos{kind.upper()}: {len(angles)} calls")


if __name__ == "__main__":
    generatePatterns()
