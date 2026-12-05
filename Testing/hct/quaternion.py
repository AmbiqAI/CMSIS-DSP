"""QuaternionMathFunctions for helia-core-tester, recorded from the plain C host reference.

A quaternion is four float32 values (w, x, y, z), a rotation nine (3x3, row order). Each kernel loops over the
quaternions one at a time (one Helium vector each), so counts are 0, 1, a few around the 4-lane width and a long odd
one. CMSIS-DSP has no float16 quaternion functions.

Values: "unit" draws components in [-1, 1], "wide" in [-1e3, 1e3], "normalized" draws unit quaternions, "edges" picks
components from 0, +-1, +-0.5, 2 and +-1e15. Quaternions inverse and normalize divide by are never zero.
quaternion2rotation is given unit quaternions (as documented) and the 12 with components in {0, +-1, +-1/2};
rotation2quaternion is given rotation matrices of unit quaternions with w, x, y or z the largest component (x, y, z with
|w| small, so the trace is not positive), one per branch of the kernel, random ones, and the identity and 180-degree
turns, whose diagonals tie.

Excluded: the Helium arm_quaternion_product_f32 and arm_quaternion_product_single_f32 (cortex-m55) chain the products
into VCMLA fused multiply-adds, which fuse other terms than GCC's contraction of the plain C kernel and sum r[2] and r[3]
in another order: ((a0*b2 - a1*b3) + a2*b0) + a3*b1 and ((a0*b3 + a1*b2) - a2*b1) + a3*b0. Where the terms cancel the
results differ by more than the float tolerance, so the cases in EXCLUDED, which fail on cortex-m55 only, are left out.
"""

import itertools

import numpy as np

from helia_core_tester.pack import CaseSpec, PackError

HCT_PACK_API = "1.5"

FAMILY = "QuaternionMathFunctions"
# entry: (input pointers, output pointer, values in per input quaternion, values out per quaternion)
OPS = {
    "arm_quaternion_norm_f32": (("pInputQuaternions",), "pNorms", 4, 1),
    "arm_quaternion_inverse_f32": (("pInputQuaternions",), "pInverseQuaternions", 4, 4),
    "arm_quaternion_conjugate_f32": (("inputQuaternions",), "pConjugateQuaternions", 4, 4),
    "arm_quaternion_normalize_f32": (("inputQuaternions",), "pNormalizedQuaternions", 4, 4),
    "arm_quaternion_product_f32": (("qa", "qb"), "r", 4, 4),
    "arm_quaternion_product_single_f32": (("qa", "qb"), "r", 4, 4),
    "arm_quaternion2rotation_f32": (("pInputQuaternions",), "pOutputRotations", 4, 9),
    "arm_rotation2quaternion_f32": (("pInputRotations",), "pOutputQuaternions", 9, 4),
}
NONZERO = ("arm_quaternion_inverse_f32", "arm_quaternion_normalize_f32")
COUNTS = (0, 1, 2, 3, 4, 5, 8, 17)
ARRAY_KINDS = ("unit", "wide", "normalized", "edges")
KINDS = {entry: ARRAY_KINDS for entry in OPS}
KINDS["arm_quaternion2rotation_f32"] = ("normalized", "axes")
KINDS["arm_rotation2quaternion_f32"] = ("w", "x", "y", "z", "normalized", "ties")
SINGLE_DRAWS = 4
EXCLUDED = {
    "quaternion_product_f32_n4_edges": "Helium sums r[3] of quaternion 1 in another order; +-1e15 terms cancel",
    "quaternion_product_f32_n8_edges": "Helium sums r[2] of quaternion 3 in another order; +-1e15 terms cancel",
    "quaternion_product_f32_n8_wide": "Helium fuses and orders the products of quaternion 2 otherwise; terms cancel",
    "quaternion_product_single_f32_wide_2": "Helium sums r[3] in another order; terms cancel (5e5 to 2e4)",
}
EDGES = (0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 1.0e15, -1.0e15)
# The 12 unit quaternions with components in {0, +-1, +-1/2}, one of each pair q, -q.
AXES = tuple(sorted(q for q in itertools.product((0.0, 1.0, -1.0, 0.5, -0.5), repeat=4)
                    if sum(c * c for c in q) == 1.0 and next(c for c in q if c) > 0))
TIES = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
        (0, 0.5 ** 0.5, 0.5 ** 0.5, 0), (0, 0.5 ** 0.5, 0, 0.5 ** 0.5), (0, 0, 0.5 ** 0.5, 0.5 ** 0.5))


def _n(case, entry):
    n = case.values.get("n")
    if entry == "arm_quaternion_product_single_f32":
        if n is not None:
            raise PackError(f"{case.name}: {entry} takes one quaternion, not a count")
        return 1
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise PackError(f"{case.name}: n must be a non-negative integer, got {n!r}")
    return n


def _unit_quaternions(case, n, dominant=None):
    q = case.rng.normal(size=(n, 4))
    if dominant is not None:
        lead = np.abs(q).max(axis=1) + case.rng.uniform(0.1, 1.0, n)
        if dominant:
            q[:, 0] *= 0.25
        q[:, dominant] = np.where(q[:, dominant] < 0, -lead, lead)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return q / norms


def _rotations(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], axis=1)
    return r.astype(np.float32).reshape(-1)


def _quaternions(case, entry, kind, n):
    if kind == "unit":
        q = case.rng.uniform(-1.0, 1.0, (n, 4)).astype(np.float32)
    elif kind == "wide":
        q = case.rng.uniform(-1.0e3, 1.0e3, (n, 4)).astype(np.float32)
    elif kind == "normalized":
        q = _unit_quaternions(case, n).astype(np.float32)
    elif kind == "edges":
        q = case.rng.choice(np.array(EDGES, dtype=np.float32), (n, 4))
    elif kind == "axes":
        q = np.array(AXES, dtype=np.float32)[case.rng.integers(0, len(AXES), n)]
    else:
        raise PackError(f"{case.name}: values {kind!r} do not apply to {entry}")
    if entry in NONZERO:
        q[~q.any(axis=1), 0] = 1.0
    return q.reshape(-1)


def _rotation_inputs(case, kind, n):
    if kind in ("w", "x", "y", "z"):
        return _rotations(_unit_quaternions(case, n, "wxyz".index(kind)))
    if kind == "normalized":
        return _rotations(_unit_quaternions(case, n))
    if kind == "ties":
        return _rotations(np.array(TIES, dtype=np.float64)[np.arange(n) % len(TIES)])
    raise PackError(f"{case.name}: values {kind!r} do not apply to arm_rotation2quaternion_f32")


def quaternion(case):
    entry = case.entry
    if entry not in OPS:
        raise PackError(f"{case.name}: {entry} is not a quaternion function this module generates")
    inputs, output, width_in, width_out = OPS[entry]
    for name in inputs + (output,):
        if case.param(name).element != "float32_t":
            raise PackError(f"{case.name}: {entry}.{name} is {case.param(name).element}, not float32_t")
    kind = case.values.get("values")
    if kind not in KINDS[entry]:
        raise PackError(f"{case.name}: values {kind!r} do not apply to {entry}")
    n = _n(case, entry)
    if entry == "arm_rotation2quaternion_f32":
        arrays = {inputs[0]: _rotation_inputs(case, kind, n)}
    else:
        arrays = {name: _quaternions(case, entry, kind, n) for name in inputs}
    if any(a.size != width_in * n for a in arrays.values()):
        raise PackError(f"{case.name}: an input of {entry} does not hold {n} quaternions")
    scalars = {} if entry == "arm_quaternion_product_single_f32" else {"nbQuaternions": n}
    return CaseSpec(arrays=arrays, output=output, output_count=width_out * n, scalars=scalars)


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    docs = []
    for entry in OPS:
        if entry not in functions:
            continue
        stem = entry.removeprefix("arm_").removesuffix("_f32")
        for kind in KINDS[entry]:
            if entry == "arm_quaternion_product_single_f32":
                cases = [(f"{stem}_f32_{kind}_{draw}", {"values": kind, "draw": draw}) for draw in range(SINGLE_DRAWS)]
            else:
                cases = [(f"{stem}_f32_n{n}_{kind}", {"n": n, "values": kind}) for n in COUNTS]
            docs += [{"schema": "hct/descriptor/1", "name": name, "entry": entry, "params": params}
                     for name, params in cases if name not in EXCLUDED]
    return {f"{FAMILY}/quaternion.yaml": docs} if docs else {}


def register(pack):
    pack.generator("quaternion.quaternion", quaternion, entries=list(OPS))
    pack.descriptor_source(descriptors)
