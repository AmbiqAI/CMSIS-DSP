"""Matrix decompositions and solvers for helia-core-tester, recorded from the plain C host reference.

Cholesky, LDL^t, QR, inverse, the triangular solves and the Householder transform, f32 and f64, plus the
arm_mat_init_* functions, whose numRows and numCols are compared. Inputs are conditioned so the results are stable
to the float tolerance: SPD matrices for Cholesky, diagonally dominant ones (of either sign) or rank-deficient ones
with exact zero rows and columns for LDL^t, triangular matrices with diagonals of magnitude at least 0.5 for the
solves. The triangle a solve does not read holds large values in the junk cases. Every output is compared,
including the triangle arm_mat_cholesky_* leaves unwritten (it keeps the zeroed buffer).

Not covered:
- The error statuses (ARM_MATH_DECOMPOSITION_FAILURE, ARM_MATH_SINGULAR, ARM_MATH_SIZE_MISMATCH): every entry here
  but arm_householder_* takes matrix instances, and hct (pack API 1.5) checks success only for a case with struct
  operands. Cases succeed, and hct checks that they do.
- float16 (arm_mat_*_f16, arm_householder_f16): left for a separate f16 change.
- EXCLUDED, each with the cortex-m55 defect it would fail on.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, Output, PackError

HCT_PACK_API = "1.5"

FAMILY = "MatrixFunctions"
DTYPES = {"f32": np.float32, "f64": np.float64}
THRESHOLD = {"f32": 1.0e-12, "f64": 1.0e-16}
SQUARE = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12)
# (rows, cols) of the right-hand side of a triangular solve.
SOLVE_SHAPES = ((1, 1), (2, 3), (3, 4), (4, 1), (4, 5), (5, 8), (7, 2), (8, 9), (9, 4), (12, 12))
# (rows, cols) of the QR input; rows >= cols.
QR_SHAPES = ((1, 1), (2, 2), (3, 2), (4, 4), (5, 3), (6, 6), (7, 1), (8, 5), (9, 9), (12, 7))
HOUSEHOLDER_SIZES = (1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17)
KINDS = {
    "cholesky": ("spd", "scaled", "diag"),
    "inverse": ("general", "scaled", "perm"),
    "ldlt": ("spd", "indefinite", "rankdef"),
    "solve_lower_triangular": ("unit", "junk", "wide"),
    "solve_upper_triangular": ("unit", "junk", "wide"),
    "qr": ("unit", "wide", "rankdef"),
    "householder": ("pos", "neg", "wide", "e1", "small", "thr_below", "thr_above"),
}
OPS = tuple(KINDS)
# The Helium arm_mat_ldlt_f32 updates rows w..w+3 for w = k+1, k+5, ... while w < n, so every pivot step k with
# n - k - 1 > 0 rows below it, not a multiple of 4, reads and writes rows past the end of l. A step runs for each
# non-zero pivot: n of them for spd and indefinite, n // 2 for rankdef. With n >= 2 steps 0 and 1 (n - 1 and n - 2
# rows) cannot both be aligned, and a rank-1 rankdef (n = 2, 3) runs only step 0 with 1 or 2 rows, so every f32 case
# but n = 1, where no row update runs, is excluded.
_LDLT_OVERRUN = "Helium arm_mat_ldlt_f32 reads and writes up to three rows past the end of l"
EXCLUDED = {
    **{f"mat_ldlt_f32_{n}x{n}_{kind}": _LDLT_OVERRUN for n in SQUARE if n > 1 for kind in KINDS["ldlt"]},
    "mat_qr_f32_9x9_wide": "Helium arm_mat_qr_f32 sums in lane order; R[6][7] is 4.5e-6 relative from the plain C",
}
INIT_SUFFIXES = ("f32", "f64", "q31", "q15", "q7")
INIT_DTYPES = {"f32": np.float32, "f64": np.float64, "q31": np.int32, "q15": np.int16, "q7": np.int8}
INIT_SHAPES = ((0, 0), (1, 1), (3, 5), (16, 1), (65535, 2))


def _entry(op, suffix):
    return f"arm_householder_{suffix}" if op == "householder" else f"arm_mat_{op}_{suffix}"


def _split(case):
    for op in OPS:
        for suffix in DTYPES:
            if case.entry == _entry(op, suffix):
                return op, suffix
    raise PackError(f"{case.name}: {case.entry} is not an entry matrix_decomp generates")


def _size(case, key, low=1, high=64):
    value = case.values.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise PackError(f"{case.name}: {key} must be an integer in {low}..{high}, got {value!r}")
    return value


def _kind(case, op):
    kind = case.values.get("values")
    if kind not in KINDS[op]:
        raise PackError(f"{case.name}: values {kind!r} is not one of {KINDS[op]}")
    return kind


def _matrix(suffix, rows, cols, data):
    return Instance(init=f"arm_mat_init_{suffix}", args={"nRows": rows, "nColumns": cols, "pData": data})


def _out(suffix, rows, cols):
    return _matrix(suffix, rows, cols, Output())


def _flat(values, dtype):
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64).astype(dtype).reshape(-1))
    if not np.all(np.isfinite(array)):
        raise PackError("a generated matrix is not finite")
    return array


def _spd(rng, n):
    b = rng.uniform(-1.0, 1.0, (n, n))
    return b @ b.T / n + np.eye(n)


def _scales(rng, n):
    return 10.0 ** rng.uniform(-2.0, 2.0, n)


def _cholesky(rng, n, kind):
    if kind == "diag":
        return np.diag(rng.uniform(0.25, 4.0, n))
    a = _spd(rng, n)
    if kind == "scaled":
        d = _scales(rng, n)
        a = a * np.outer(d, d)
    return a


def _inverse(rng, n, kind):
    if kind == "perm":
        values = rng.choice([-1.0, 1.0], n) * 2.0 ** rng.integers(-4, 5, n)
        return np.eye(n)[rng.permutation(n)] * values[:, None]
    a = rng.uniform(-1.0, 1.0, (n, n)) + np.diag(rng.choice([-1.0, 1.0], n))
    if kind == "scaled":
        a = a * np.outer(_scales(rng, n), _scales(rng, n))
    return a


def _ldlt(rng, n, kind):
    if kind == "spd":
        return _spd(rng, n)
    if kind == "indefinite":
        a = rng.uniform(-1.0, 1.0, (n, n))
        a = (a + a.T) / 2.0
        np.fill_diagonal(a, 0.0)
        diag = (np.abs(a).sum(axis=1) + rng.uniform(0.5, 2.0, n)) * rng.choice([-1.0, 1.0], n)
        return a + np.diag(diag)
    rank = n // 2
    a = np.zeros((n, n))
    if rank:
        a[:rank, :rank] = _spd(rng, rank)
    order = rng.permutation(n)
    return a[np.ix_(order, order)]


def _triangular(rng, n, kind, lower):
    t = rng.uniform(-1.0, 1.0, (n, n)) / n
    np.fill_diagonal(t, rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 2.0, n))
    keep = np.tril(np.ones((n, n), dtype=bool)) if lower else np.triu(np.ones((n, n), dtype=bool))
    other = rng.uniform(-1.0e3, 1.0e3, (n, n)) if kind == "junk" else np.zeros((n, n))
    return np.where(keep, t, other)


def decomposition(case):
    op, suffix = _split(case)
    dtype = DTYPES[suffix]
    kind = _kind(case, op)
    rng = case.rng
    if op == "householder":
        n = _size(case, "n")
        x = rng.uniform(-1.0, 1.0, n)
        threshold = THRESHOLD[suffix]
        if kind == "pos":
            x[0] = abs(x[0]) + 0.125
        elif kind == "neg":
            x[0] = -abs(x[0])
        elif kind == "wide":
            x *= 10.0 ** rng.uniform(-3.0, 3.0, n)
        elif kind == "e1":
            x[1:] = 0.0
        elif kind == "small":
            x[1:] *= 1.0e-9 if suffix == "f32" else 1.0e-11
        else:
            threshold = 0.5
            norm = np.linalg.norm(x[1:])
            if norm > 0.0:
                x[1:] *= (0.5 if kind == "thr_below" else 1.0) / norm
        return CaseSpec(arrays={"pSrc": _flat(x, dtype)}, scalars={"threshold": threshold, "blockSize": n},
                        outputs={"return": 1, "pOut": n})
    if op == "qr":
        rows, cols = _size(case, "rows"), _size(case, "cols")
        if rows < cols:
            raise PackError(f"{case.name}: QR needs rows >= cols, got {rows}x{cols}")
        a = rng.uniform(-1.0, 1.0, (rows, cols))
        if kind == "wide":
            a *= 1.0e3
        elif kind == "rankdef":
            a[:, rng.integers(0, cols)] = 0.0
        return CaseSpec(arrays={"pTmpA": np.zeros(rows, dtype=dtype), "pTmpB": np.zeros(rows, dtype=dtype)},
                        scalars={"threshold": THRESHOLD[suffix]},
                        outputs={"pOutR.pData": rows * cols, "pOutQ.pData": rows * rows, "pOutTau": cols},
                        instances={"pSrc": _matrix(suffix, rows, cols, _flat(a, dtype)),
                                   "pOutR": _out(suffix, rows, cols), "pOutQ": _out(suffix, rows, rows)})
    n = _size(case, "n")
    if op in ("solve_lower_triangular", "solve_upper_triangular"):
        cols = _size(case, "cols")
        t = _triangular(rng, n, kind, op == "solve_lower_triangular")
        rhs = rng.uniform(-1.0, 1.0, (n, cols)) * (1.0e3 if kind == "wide" else 1.0)
        name = "lt" if op == "solve_lower_triangular" else "ut"
        return CaseSpec(arrays={}, outputs={"dst.pData": n * cols},
                        instances={name: _matrix(suffix, n, n, _flat(t, dtype)),
                                   "a": _matrix(suffix, n, cols, _flat(rhs, dtype)), "dst": _out(suffix, n, cols)})
    if op == "ldlt":
        a = _ldlt(rng, n, kind)
        return CaseSpec(arrays={}, outputs={"l.pData": n * n, "d.pData": n * n, "pp": n},
                        instances={"src": _matrix(suffix, n, n, _flat(a, dtype)), "l": _out(suffix, n, n),
                                   "d": _out(suffix, n, n)})
    a = _cholesky(rng, n, kind) if op == "cholesky" else _inverse(rng, n, kind)
    return CaseSpec(arrays={}, outputs={"dst.pData": n * n},
                    instances={"src": _matrix(suffix, n, n, _flat(a, dtype)), "dst": _out(suffix, n, n)})


def init(case):
    suffix = case.entry.removeprefix("arm_mat_init_")
    if suffix not in INIT_DTYPES:
        raise PackError(f"{case.name}: {case.entry} is not an init matrix_decomp generates")
    rows, cols = _size(case, "rows", 0, 0xFFFF), _size(case, "cols", 0, 0xFFFF)
    dtype = INIT_DTYPES[suffix]
    data = np.arange(1, 5).astype(dtype)
    return CaseSpec(arrays={"pData": data}, scalars={"nRows": rows, "nColumns": cols},
                    outputs={"S.numRows": 1, "S.numCols": 1},
                    instances={"S": Instance(args={"numRows": 7, "numCols": 9, "pData": np.zeros(1, dtype=dtype)})})


def _doc(name, entry, **params):
    return {"schema": "hct/descriptor/1", "name": name, "entry": entry, "params": params}


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    files = {}
    for op in OPS:
        for suffix in DTYPES:
            entry = _entry(op, suffix)
            if entry not in functions:
                continue
            docs = files.setdefault(f"{FAMILY}/{op}.yaml", [])
            for kind in KINDS[op]:
                if op == "householder":
                    for n in HOUSEHOLDER_SIZES:
                        docs.append(_doc(f"householder_{suffix}_n{n}_{kind}", entry, n=n, values=kind))
                elif op == "qr":
                    for rows, cols in QR_SHAPES:
                        docs.append(_doc(f"mat_qr_{suffix}_{rows}x{cols}_{kind}", entry, rows=rows, cols=cols,
                                         values=kind))
                elif op.startswith("solve_"):
                    for n, cols in SOLVE_SHAPES:
                        docs.append(_doc(f"mat_{op}_{suffix}_{n}x{cols}_{kind}", entry, n=n, cols=cols, values=kind))
                else:
                    for n in SQUARE:
                        docs.append(_doc(f"mat_{op}_{suffix}_{n}x{n}_{kind}", entry, n=n, values=kind))
    for suffix in INIT_SUFFIXES:
        entry = f"arm_mat_init_{suffix}"
        if entry not in functions:
            continue
        for rows, cols in INIT_SHAPES:
            files.setdefault(f"{FAMILY}/init.yaml", []).append(
                _doc(f"mat_init_{suffix}_{rows}x{cols}", entry, rows=rows, cols=cols))
    for rel, docs in files.items():
        files[rel] = [doc for doc in docs if doc["name"] not in EXCLUDED]
    return files


def register(pack):
    pack.generator("matrix_decomp.decomposition", decomposition,
                   entries=[_entry(op, suffix) for op in OPS for suffix in DTYPES])
    pack.generator("matrix_decomp.init", init, entries=[f"arm_mat_init_{s}" for s in INIT_SUFFIXES])
    pack.descriptor_source(descriptors)
