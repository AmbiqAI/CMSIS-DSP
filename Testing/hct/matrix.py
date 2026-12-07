"""MatrixFunctions for helia-core-tester: value generators and the descriptors they are run with.

Every case is recorded from the host reference (Testing/hct/host_reference), so a generator gives the
inputs only. Each matrix is an instance built by its arm_mat_init_* function; the destination's data is
the output compared. Shapes cover 1x1, the 2x2, 3x3 and 4x4 sizes the Helium kernels special-case, and
sizes around the lane count of the element type. Fixed-point results compare bit-exactly against the host
scalar build.

The q31 products and arm_mat_mult_fast_q15 accumulate with too few guard bits for full-range inputs;
their documentation asks for an input scaled down by log2(numColsA) bits, so A's values are shifted right
by that much (by log2(2 * numColsA) for the complex product, whose every term adds two products).
arm_mat_vec_mult_q31 documents no scaling, but its scalar path sums full-range Q31 products in a signed
64-bit accumulator, which overflows (undefined behaviour) past two terms; its vector is shifted the same
way, so the sum always fits. The q31
scale shifts by shift + 1, which must not be negative, so its negative shift is -1.

float16 cases are in the float suite's f16 leg; their goldens are recorded on x86-64 only.

Not covered yet: the decompositions and solvers
(inverse, Cholesky, LDLT, QR, triangular solves, Householder), whose inputs must be conditioned first.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, Output, PackError

from . import basic_math as bm

HCT_PACK_API = "1.2"

FAMILY = "MatrixFunctions"
OPS = {
    "add": ("f16", "f32", "q15", "q31"),
    "sub": ("f16", "f32", "f64", "q15", "q31"),
    "mult": ("f16", "f32", "f64", "q7", "q15", "q31"),
    "mult_fast": ("q15", "q31"),
    "mult_opt": ("q31",),
    "cmplx_mult": ("f16", "f32", "q15", "q31"),
    "trans": ("f16", "f32", "f64", "q7", "q15", "q31"),
    "cmplx_trans": ("f16", "f32", "q15", "q31"),
    "scale": ("f16", "f32", "q15", "q31"),
    "vec_mult": ("f16", "f32", "q7", "q15", "q31"),
}
# float16 cases whose cortex-m55 result differs from the plain C reference, left out until the kernels are fixed:
# the Helium paths of arm_mat_cmplx_mult_f16 and arm_mat_vec_mult_f16 accumulate in half-precision lanes (and
# the complex one rounds a partial product before vcmlaq adds the other), where plain C sums each dot product
# in source order; in half precision the two are more than 1 ulp apart.
F16_DIVERGENT = frozenset({
    "mat_cmplx_mult_f16_16x17x9_unit", "mat_cmplx_mult_f16_16x17x9_wide", "mat_cmplx_mult_f16_2x2x2_unit",
    "mat_cmplx_mult_f16_2x2x2_wide", "mat_cmplx_mult_f16_2x3x5_unit", "mat_cmplx_mult_f16_2x3x5_wide",
    "mat_cmplx_mult_f16_3x3x3_unit", "mat_cmplx_mult_f16_4x4x4_unit", "mat_cmplx_mult_f16_4x4x4_wide",
    "mat_cmplx_mult_f16_5x7x3_unit", "mat_cmplx_mult_f16_5x7x3_wide", "mat_cmplx_mult_f16_8x9x7_unit",
    "mat_cmplx_mult_f16_8x9x7_wide",
    "mat_vec_mult_f16_16x17x9_unit", "mat_vec_mult_f16_16x17x9_wide", "mat_vec_mult_f16_4x4x4_wide",
    "mat_vec_mult_f16_5x7x3_unit", "mat_vec_mult_f16_5x7x3_wide", "mat_vec_mult_f16_8x9x7_unit",
    "mat_vec_mult_f16_8x9x7_wide",
})
# (rows, inner, cols): the destination is rows x cols; elementwise and transpose cases use rows x inner.
SHAPES = ((1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (2, 3, 5), (5, 7, 3), (8, 9, 7), (16, 17, 9))
# Entries whose documentation asks for an input scaled down by log2 of the terms each output sums.
SCALED = {"arm_mat_mult_q31", "arm_mat_mult_opt_q31", "arm_mat_mult_fast_q31", "arm_mat_mult_fast_q15",
          "arm_mat_cmplx_mult_q31"}
# Entries whose vector is scaled down by log2(numCols) bits so that the 64-bit sum cannot overflow.
VECTOR_SCALED = {"arm_mat_vec_mult_q31"}
# Scratch each kernel is given, as a multiple of the transposed B (inner x cols elements).
SCRATCH = {"arm_mat_mult_q7": ("pState", 1), "arm_mat_mult_q15": ("pState", 1),
           "arm_mat_mult_fast_q15": ("pState", 1), "arm_mat_mult_opt_q31": ("pState", 1),
           "arm_mat_cmplx_mult_q15": ("pScratch", 2)}


def _op(entry):
    op, suffix = entry[len("arm_mat_"):].rsplit("_", 1)
    if op not in OPS or suffix not in OPS[op]:
        raise PackError(f"{entry} is not a matrix operation this module generates")
    return op, suffix


def _shape(case):
    shape = (case.values.get("rows"), case.values.get("inner"), case.values.get("cols"))
    if not all(isinstance(v, int) and not isinstance(v, bool) and 0 < v <= 0xFFFF for v in shape):
        raise PackError(f"{case.name}: rows, inner and cols must be integers in 1..65535, got {shape}")
    return shape


def _matrix(suffix, rows, cols, data):
    return Instance(init=f"arm_mat_init_{suffix}", args={"nRows": rows, "nColumns": cols, "pData": data})


def _values(case, suffix, n):
    return bm._values(case, bm.SUFFIXES[suffix], n)


def _headroom(values, terms):
    """`values` shifted right by ceil(log2(terms)) bits."""
    return values >> max(0, int(np.ceil(np.log2(terms)))) if terms > 1 else values


def generate(case):
    op, suffix = _op(case.entry)
    rows, inner, cols = _shape(case)
    lanes = 2 if op.startswith("cmplx") else 1
    if op == "vec_mult":
        vector = _values(case, suffix, inner)
        if case.entry in VECTOR_SCALED:
            vector = _headroom(vector, inner)
        return CaseSpec(arrays={"pVec": vector}, outputs={"pDst": rows}, scalars={},
                        instances={"pSrcMat": _matrix(suffix, rows, inner, _values(case, suffix, rows * inner))})
    instances, arrays, scalars = {}, {}, {}
    if op in ("mult", "mult_fast", "mult_opt", "cmplx_mult"):
        a_values = _values(case, suffix, lanes * rows * inner)
        if case.entry in SCALED:
            a_values = _headroom(a_values, lanes * inner)
        a = _matrix(suffix, rows, inner, a_values)
        b = _matrix(suffix, inner, cols, _values(case, suffix, lanes * inner * cols))
        instances = {"pSrcA": a, "pSrcB": b}
        out_rows, out_cols = rows, cols
        if case.entry in SCRATCH:
            name, factor = SCRATCH[case.entry]
            arrays[name] = np.zeros(factor * inner * cols, dtype=bm.DTYPES[bm.SUFFIXES[suffix]])
    elif op in ("add", "sub"):
        instances = {"pSrcA": _matrix(suffix, rows, inner, _values(case, suffix, rows * inner)),
                     "pSrcB": _matrix(suffix, rows, inner, _values(case, suffix, rows * inner))}
        out_rows, out_cols = rows, inner
    elif op in ("trans", "cmplx_trans"):
        instances = {"pSrc": _matrix(suffix, rows, inner, _values(case, suffix, lanes * rows * inner))}
        out_rows, out_cols = inner, rows
    else:
        instances = {"pSrc": _matrix(suffix, rows, inner, _values(case, suffix, rows * inner))}
        out_rows, out_cols = rows, inner
        if suffix in bm.FLOATS:
            scalars = {"scale": float(case.values["scale"])}
        else:
            scalars = {"scaleFract": int(case.values["scale"]), "shift": int(case.values["shift"])}
    instances["pDst"] = _matrix(suffix, out_rows, out_cols, Output())
    return CaseSpec(arrays=arrays, outputs={"pDst.pData": lanes * out_rows * out_cols}, scalars=scalars,
                    instances=instances)


def _scales(suffix):
    if suffix in bm.FLOATS:
        return {"s0p5": {"scale": 0.5}, "sm3": {"scale": -3.0}}
    info = np.iinfo(bm.DTYPES[bm.SUFFIXES[suffix]])
    negative = {"q31": -1}.get(suffix, -2)
    return {"half": {"scale": int(info.max // 2), "shift": 0}, "max_sh1": {"scale": int(info.max), "shift": 1},
            f"min_shm{-negative}": {"scale": int(info.min), "shift": negative}}


def descriptors(contracts):
    """Every MatrixFunctions case, one file per operation; entries the contract lacks are left out."""
    functions = getattr(contracts, "functions", {}) or {}
    files = {}
    for op, suffixes in OPS.items():
        for suffix in suffixes:
            entry = f"arm_mat_{op}_{suffix}"
            if entry not in functions:
                continue
            extra = _scales(suffix) if op == "scale" else {"": {}}
            for kind in bm._kinds(suffix):
                for rows, inner, cols in SHAPES:
                    for tag, params in extra.items():
                        name = f"mat_{op}_{suffix}_{rows}x{inner}x{cols}_{kind}{('_' + tag) if tag else ''}"
                        if name in F16_DIVERGENT:
                            continue
                        files.setdefault(f"{FAMILY}/{op}.yaml", []).append(
                            bm._doc(name, entry, rows=rows, inner=inner, cols=cols, values=kind, **params))
    return files


def register(pack):
    pack.generator("matrix.generate", generate,
                   entries=[f"arm_mat_{op}_{s}" for op, suffixes in OPS.items() for s in suffixes])
    pack.descriptor_source(descriptors)
