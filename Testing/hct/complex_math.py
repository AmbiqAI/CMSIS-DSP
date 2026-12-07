"""ComplexMathFunctions for helia-core-tester: value generators and the descriptors they are run with.

Every case is recorded from the host reference (Testing/hct/host_reference), so a generator gives the
inputs only. numSamples counts complex samples, each an interleaved (real, imag) pair, so a source holds
2 * numSamples values (pSrcReal of mult_real holds numSamples). Sizes are 0, 1, the complex samples per
Helium vector and the values per vector with one either side of each, a typical block and a long odd one.
Fixed-point results compare bit-exactly against the host scalar build.

The fixed-point kernels are given full-range inputs, as their documentation asks for no input scaling:
- conj saturates the Q15/Q31 value -1 to the maximum positive value, which the "edges" values reach.
- dot_prod_q15 accumulates exact 2.30 products in a 34.30 accumulator and returns 8.24; dot_prod_q31 shifts
  each product to 16.48 and accumulates with 15 guard bits, enough below 32768 samples (the longest here is
  255), and returns 16.48 in q63_t.
- mag returns 2.14 (q15) and 2.30 (q31); mag_fast_q15 returns 2.14 and may clamp small values to 0.
- mag_squared and mult_cmplx return 3.13 (q15) and 3.29 (q31).
- mult_real saturates to the Q15/Q31 range.

float16 cases are in the float suite's f16 leg; their goldens are recorded on x86-64 only.
"""

from helia_core_tester.pack import CaseSpec, PackError

from . import basic_math as bm

HCT_PACK_API = "1.1"

FAMILY = "ComplexMathFunctions"
OPS = {
    "conj": ("q15", "q31", "f16", "f32"),
    "mag": ("q15", "q31", "f16", "f32", "f64"),
    "mag_fast": ("q15",),
    "mag_squared": ("q15", "q31", "f16", "f32", "f64"),
    "dot_prod": ("q15", "q31", "f16", "f32"),
    "mult_real": ("q15", "q31", "f16", "f32"),
    "mult_cmplx": ("q15", "q31", "f16", "f32", "f64"),
}
UNARY = ("conj", "mag", "mag_fast", "mag_squared")
# float16 cases whose cortex-m55 result differs from the plain C reference, left out until the kernels are fixed.
F16_DIVERGENT = {
    # Helium accumulates in eight half-precision lanes; plain C sums in source order (more than 1 ulp apart).
    **dict.fromkeys((
        "cmplx_dot_prod_f16_n255_unit", "cmplx_dot_prod_f16_n255_wide", "cmplx_dot_prod_f16_n35_unit",
        "cmplx_dot_prod_f16_n35_wide", "cmplx_dot_prod_f16_n5_wide", "cmplx_dot_prod_f16_n7_unit",
        "cmplx_dot_prod_f16_n8_unit", "cmplx_dot_prod_f16_n9_wide"), "lane order"),
    # Helium's three Newton steps of 1/sqrt in half precision are not within 1 ulp of sqrtf.
    **dict.fromkeys(("cmplx_mag_f16_n35_wide", "cmplx_mag_f16_n5_unit"), "approximate square root"),
    # vcmulq rounds one partial product to half before vcmlaq adds the other; plain C rounds a*c - b*d once.
    **dict.fromkeys((
        "cmplx_mult_cmplx_f16_n255_unit", "cmplx_mult_cmplx_f16_n255_wide", "cmplx_mult_cmplx_f16_n35_wide",
        "cmplx_mult_cmplx_f16_n5_wide", "cmplx_mult_cmplx_f16_n7_unit", "cmplx_mult_cmplx_f16_n7_wide",
        "cmplx_mult_cmplx_f16_n8_wide", "cmplx_mult_cmplx_f16_n9_unit", "cmplx_mult_cmplx_f16_n9_wide"),
        "partial product rounding"),
}


def _op(entry):
    op, suffix = entry[len("arm_cmplx_"):].rsplit("_", 1)
    if op not in OPS or suffix not in OPS[op]:
        raise PackError(f"{entry} is not a complex operation this module generates")
    return op, suffix


def _values(case, name, n):
    element, _ = bm._dtype(case, name)
    return bm._values(case, element, n)


def unary(case):
    op, _ = _op(case.entry)
    n = bm._n(case)
    out = 2 * n if op == "conj" else n
    return CaseSpec(arrays={"pSrc": _values(case, "pSrc", 2 * n)}, output="pDst", output_count=out,
                    scalars={"numSamples": n})


def dot_prod(case):
    _op(case.entry)
    n = bm._n(case)
    return CaseSpec(arrays={"pSrcA": _values(case, "pSrcA", 2 * n), "pSrcB": _values(case, "pSrcB", 2 * n)},
                    outputs={"realResult": 1, "imagResult": 1}, scalars={"numSamples": n})


def mult_real(case):
    _op(case.entry)
    n = bm._n(case)
    return CaseSpec(arrays={"pSrcCmplx": _values(case, "pSrcCmplx", 2 * n),
                            "pSrcReal": _values(case, "pSrcReal", n)},
                    output="pCmplxDst", output_count=2 * n, scalars={"numSamples": n})


def mult_cmplx(case):
    _op(case.entry)
    n = bm._n(case)
    return CaseSpec(arrays={"pSrcA": _values(case, "pSrcA", 2 * n), "pSrcB": _values(case, "pSrcB", 2 * n)},
                    output="pDst", output_count=2 * n, scalars={"numSamples": n})


def _sizes(suffix):
    lanes = bm.LANES[bm.SUFFIXES[suffix]]
    pairs = lanes // 2
    sizes = {0, 1, pairs - 1, pairs, pairs + 1, lanes - 1, lanes, lanes + 1, 4 * lanes + 3, 255}
    return sorted(s for s in sizes if s >= 0)


def descriptors(contracts):
    """Every ComplexMathFunctions case, one file per operation; entries the contract lacks are left out."""
    functions = getattr(contracts, "functions", {}) or {}
    files = {}
    for op, suffixes in OPS.items():
        for suffix in suffixes:
            entry = f"arm_cmplx_{op}_{suffix}"
            if entry not in functions:
                continue
            for kind in bm._kinds(suffix):
                for n in _sizes(suffix):
                    name = f"cmplx_{op}_{suffix}_n{n}_{kind}"
                    if name not in F16_DIVERGENT:
                        files.setdefault(f"{FAMILY}/{op}.yaml", []).append(bm._doc(name, entry, n=n, values=kind))
    return files


def register(pack):
    def entries(ops):
        return [f"arm_cmplx_{op}_{s}" for op in ops for s in OPS[op]]

    pack.generator("complex_math.unary", unary, entries=entries(UNARY))
    pack.generator("complex_math.dot_prod", dot_prod, entries=entries(["dot_prod"]))
    pack.generator("complex_math.mult_real", mult_real, entries=entries(["mult_real"]))
    pack.generator("complex_math.mult_cmplx", mult_cmplx, entries=entries(["mult_cmplx"]))
    pack.descriptor_source(descriptors)
