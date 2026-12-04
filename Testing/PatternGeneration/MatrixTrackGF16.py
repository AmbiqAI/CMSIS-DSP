# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Independent, deterministic binary16 matrix test vectors.

All inputs are explicitly rounded to binary16 before the binary64 reference
calculations. No CMSIS-DSP implementation or existing pattern is imported.
"""
import struct
from pathlib import Path

import numpy as np
from scipy.linalg.lapack import dlarfg

FOLDER = Path(__file__).resolve().parents[1] / "Patterns/DSP/Matrix/MatrixTrackGF16"
SEED = 0x47563136


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def transpose(a):
    return [list(row) for row in zip(*a)]


def flatten(a):
    return np.asarray(a, dtype=np.float64).ravel().tolist()


def cases():
    rng = np.random.default_rng(SEED)
    def random_matrix(m, n):
        return (rng.integers(-8, 9, size=(m, n)) / 4).astype(np.float16).astype(np.float64).tolist()

    # Config: operation, rows, columns, inner, offsets into A, B and reference.
    configs, aa, bb, refs = [], [], [], []
    def add(op, m, n, k, a, b, ref):
        configs.extend([op, m, n, k, len(aa), len(bb), len(refs)])
        aa.extend(a)
        bb.extend(b)
        refs.extend(x + 0.0 for x in ref)  # The sign of a zero depends on the LAPACK build.

    def qr(a, no_q=False):
        m, n = a.shape
        q, _ = np.linalg.qr(a, mode="complete")
        h, tau = np.linalg.qr(a, mode="raw")  # R with the reflectors below its diagonal, transposed.
        add(11, m, n, int(no_q), flatten(a), [],
            flatten(h.T) + ([] if no_q else flatten(q)) + tau.tolist())

    for m, n, k in ((1, 1, 1), (2, 2, 2), (2, 3, 4), (3, 3, 3), (4, 4, 4),
                    (7, 9, 8), (8, 7, 9), (9, 8, 7)):
        a = random_matrix(m, n)
        b = random_matrix(m, n)
        a0, b0 = flatten(a), flatten(b)
        add(0, m, n, 0, a0, b0, [x + y for x, y in zip(a0, b0)])
        add(1, m, n, 0, a0, b0, [x - y for x, y in zip(a0, b0)])
        add(2, m, n, 0, a0, [], [x * 0.75 for x in a0])
        add(3, m, n, 0, a0, [], flatten(transpose(a)))
        c = random_matrix(m, 2 * n)
        ct = [v for j in range(n) for i in range(m) for v in c[i][2*j:2*j+2]]
        add(4, m, n, 0, flatten(c), [], ct)
        p, q = random_matrix(m, k), random_matrix(k, n)
        add(5, m, n, k, flatten(p), flatten(q), flatten(np.matmul(p, q)))

    # Every row and column count from 1 to 9 and 15 to 17.
    sizes = [*range(1, 10), 15, 16, 17]
    for m, n in [*zip(sizes, sizes), *zip(sizes, reversed(sizes))]:
        a, x = random_matrix(m, n), random_matrix(n, 1)
        add(12, m, n, 0, flatten(a), flatten(x), flatten(np.matmul(a, x)))

    # L is bidiagonal in blocks of four, diag 2 and subdiagonal +/- 1/2. Its
    # infinity-norm condition number is < (2.5)(2/3) < 2; L L^T has condition < 4.
    # Sizes 8 and 9 fill a vector of eight and start another.
    for n in (1, 2, 3, 4, 8, 9):
        lower = [[half(2 if i == j else
                       rng.choice((-0.5, 0.5)) if i == j + 1 and i % 4 else 0)
                  for j in range(n)] for i in range(n)]
        upper = transpose(lower)
        spd = np.matmul(lower, upper).astype(np.float16).astype(np.float64)
        add(6, n, n, 0, flatten(lower), [], flatten(np.linalg.inv(lower)))
        add(7, n, n, 0, flatten(spd), [], flatten(np.linalg.cholesky(spd)))
        for op, triangular in ((8, lower), (9, upper)):
            cols = 3 if n < 8 else 9
            x = random_matrix(n, cols)
            rhs = np.matmul(triangular, x).astype(np.float16).astype(np.float64)
            add(op, n, cols, 0, flatten(triangular), flatten(rhs),
                flatten(np.linalg.solve(triangular, rhs)))

    # All nontrivial reflectors have alpha +/-3 and tail norm 4. Their exact
    # norm is 5, |alpha-beta|=8 and tau=8/5, away from threshold and zero.
    # The nonzero QR columns are orthogonal with equal norm, so cond_2 = 1.
    for n in (1, 2, 7, 8, 9):
        for sign in (-1, 1):
            x = [half(sign * 3)] + ([half(4)] + [half(0)] * (n-2) if n > 1 else [])
            _, tail, tau = dlarfg(n, x[0], np.asarray(x[1:], dtype=np.float64))
            v = ([1.0] + tail.tolist()) if tau else [0.0] * n
            add(10, n, 1, 0, x, [], v + [tau])
            qr(np.asarray(x, dtype=np.float64).reshape(n, 1))

    for m, n in ((2, 2), (4, 4), (8, 8), (4, 2), (9, 4), (9, 8)):
        a = np.zeros((m, n), dtype=np.float64)
        for i in range(0, n, 2):
            a[i:i+2, i:i+2] = [[3, 4], [4, -3]]
        qr(a)
    qr(a, no_q=True)

    return configs, aa, bb, refs


def render(code, pack, values):
    width = struct.calcsize(pack) * 2
    bits = "H" if pack == "e" else "Q" if pack == "d" else "I"
    lines = [code, str(len(values))]
    for x in values:
        word = struct.unpack("<" + bits, struct.pack("<" + pack, x))[0]
        lines += [f"// {x!r}", f"0x{word:0{width}X}"]
    return "\n".join(lines) + "\n"


def patterns():
    cfg, a, b, ref = cases()
    return {"Configs1_u32.txt": render("W", "I", cfg),
            "InputsA1_f16.txt": render("H", "e", a),
            "InputsB1_f16.txt": render("H", "e", b),
            "Refs1_f64.txt": render("D", "d", ref)}


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, text in patterns().items():
        (FOLDER / name).write_text(text)
