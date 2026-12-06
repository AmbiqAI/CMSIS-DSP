"""Convolution and correlation for helia-core-tester, recorded from the plain C host reference.

Lengths pair a short and a long sequence both ways round, equal lengths, 1, and lengths around the 4-, 8- and
16-sample unrolls and their tails. The partial convolutions take a window at the start, the middle and the end of
the full result, and one that runs past it (ARM_MATH_ARGUMENT_ERROR, output untouched). A partial convolution
writes pDst[firstIndex .. firstIndex + numPoints - 1], so the compared output starts at pDst[0] and covers the
window. Inputs follow the documented scaling: the q31 kernels and the fast q15 ones take one input scaled down by
log2(min(srcALen, srcBLen)) bits (at least 1). Fixed-point outputs compare bit-exactly; the opt kernels' scratch
is given at its documented size.

Excluded (UNWRITTEN_PADDING): the correlations below with srcALen != srcBLen. Their output is
2 * max(srcALen, srcBLen) - 1 samples of which |srcALen - srcBLen| are zero padding, and these kernels leave that
padding unwritten (a kernel defect). The harness's output buffer starts zeroed, so the cases would pass without
testing it.
- arm_correlate_fast_q15, arm_correlate_fast_q31, arm_correlate_opt_q15, arm_correlate_fast_opt_q15,
  arm_correlate_opt_q7: padding unwritten (known defect).
- arm_correlate_f64: padding unwritten, as above; it has no other path.
The scalar paths (plain C and DSP) of arm_correlate_f32, _q7, _q15 and _q31 leave the padding unwritten too; only
their Helium paths write it. Their unequal-length cases are kept for the samples they do write, but pass on the
padding only because the output starts zeroed.

Excluded (EXCLUDED, by case name): cases on which a target diverges from the plain C reference (kernel defects,
reported; the harness cannot skip per CPU, so they are dropped everywhere):
- arm_conv_f32/_q7/_q15/_q31, short or unequal lengths: the Helium path reads before and past the inputs and
  faults on cortex-m55 when an input starts at the beginning of RAM.
- arm_conv_partial_f32/_q7/_q15/_q31/_fast_q15/_fast_q31, window at the end with firstIndex >= srcALen (a5_b5,
  a17_b9): the DSP path starts its last stage at the end of the window regardless of firstIndex and writes wrong
  samples.
- arm_conv_partial_q15_a17_b9_start_edges, arm_conv_q15 a7_b3/a17_b9/a33_b12 edges, arm_correlate_q15 a3_b7/a9_b17
  edges: the DSP paths' short stages use SMLALD on single sign-extended samples, adding hi * hi (1 when both are
  negative); seen on cortex-m4 and cortex-m55-dsp.
- arm_conv_f32_a33_b12_wide and _a9_b17_wide (also excluded above), arm_correlate_f32 a8_b8/a9_b17/a33_b12 wide,
  arm_conv_partial_f32_a9_b17_middle_wide: the Helium and DSP paths sum in an order whose error on wide-range data
  exceeds the float tolerance.

Not covered: float16 (see filtering_iir); the argument error of the partial opt kernels, as a pack case with scratch
(in,out) pointers checks success only; and numPoints 0, which the generic partial convolutions loop on
(firstIndex + numPoints - 1 wraps).
"""

import math

import numpy as np

from helia_core_tester.pack import CaseSpec, PackError

from . import basic_math as bm

HCT_PACK_API = "1.5"

FAMILY = "FilteringFunctions"
DTYPES = {"f32": np.float32, "f64": np.float64, "q7": np.int8, "q15": np.int16, "q31": np.int32}
FLOATS = ("f32", "f64")
CONV = ("f32", "q7", "q15", "q31", "fast_q15", "fast_q31", "opt_q7", "opt_q15", "fast_opt_q15")
CORRELATE = ("f32", "f64", "q7", "q15", "q31", "fast_q15", "fast_q31", "opt_q7", "opt_q15", "fast_opt_q15")
# Variants whose documentation asks for an input scaled down by log2(min(srcALen, srcBLen)) bits.
SCALED = ("q31", "fast_q31", "fast_q15", "fast_opt_q15")
# Correlations that leave the zero padding of unequal lengths unwritten.
UNWRITTEN_PADDING = ("fast_q15", "fast_q31", "opt_q15", "fast_opt_q15", "opt_q7", "f64")
FIXED_KINDS = ("full", "edges")
FLOAT_KINDS = ("unit", "wide")
_OVERREAD = "Helium path reads outside the inputs and faults on cortex-m55"
_LATE_WINDOW = "DSP path writes wrong samples when firstIndex >= srcALen"
_SMLALD = "DSP path's SMLALD on single samples adds hi * hi (1 when both are negative)"
_ORDER = "vectorised summation order exceeds the float tolerance on wide-range data"
EXCLUDED = {
    **{f"conv_{v}_a{a}_b{b}_{k}": _OVERREAD
       for v, pairs in (("f32", ((1, 1), (1, 6), (3, 7), (9, 17))),
                        ("q31", ((1, 1), (1, 6), (3, 7), (9, 17))),
                        ("q15", ((1, 1), (1, 6), (3, 7), (4, 4), (6, 1), (9, 17))),
                        ("q7", ((1, 1), (1, 6), (3, 7), (4, 4), (6, 1), (7, 3), (8, 8), (9, 17))))
       for a, b in pairs for k in (FLOAT_KINDS if v == "f32" else FIXED_KINDS)},
    **{f"conv_partial_{v}_a{a}_b{b}_end_{k}": _LATE_WINDOW
       for v in ("f32", "q7", "q15", "q31", "fast_q15", "fast_q31") for a, b in ((5, 5), (17, 9))
       for k in (FLOAT_KINDS if v == "f32" else FIXED_KINDS)},
    **{name: _SMLALD for name in ("conv_partial_q15_a17_b9_start_edges", "conv_q15_a7_b3_edges",
                                  "conv_q15_a17_b9_edges", "conv_q15_a33_b12_edges", "correlate_q15_a3_b7_edges",
                                  "correlate_q15_a9_b17_edges")},
    "conv_f32_a33_b12_wide": _ORDER,
    "conv_f32_a9_b17_wide": _OVERREAD + "; on the DSP path, " + _ORDER,
    "conv_partial_f32_a9_b17_middle_wide": _ORDER,
    "correlate_f32_a8_b8_wide": _ORDER,
    "correlate_f32_a9_b17_wide": _ORDER,
    "correlate_f32_a33_b12_wide": _ORDER,
}
PAIRS = ((1, 1), (1, 6), (6, 1), (4, 4), (7, 3), (3, 7), (8, 8), (17, 9), (9, 17), (33, 12))
PARTIAL_PAIRS = ((1, 1), (6, 1), (5, 5), (17, 9), (9, 17))
WINDOWS = ("start", "middle", "end")


def _variant(entry, prefix, variants):
    variant = entry.removeprefix(prefix)
    if not entry.startswith(prefix) or variant not in variants:
        raise PackError(f"{entry} is not a {prefix.rstrip('_')} entry this module generates")
    return variant, variant.rsplit("_", 1)[-1]


def _lengths(case):
    lengths = []
    for key in ("a", "b"):
        value = case.values.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 4096:
            raise PackError(f"{case.name}: {key} must be a length in 1..4096, got {value!r}")
        lengths.append(value)
    return lengths


def _signal(case, suffix, kind, n):
    if suffix in FLOATS:
        if kind not in FLOAT_KINDS:
            raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")
        limit = 1.0 if kind == "unit" else 1.0e3
        return case.rng.uniform(-limit, limit, n).astype(DTYPES[suffix])
    if kind not in FIXED_KINDS:
        raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")
    return bm._values(case, bm.SUFFIXES[suffix], n)


def _inputs(case, variant, suffix, a, b):
    kind = case.values.get("values")
    src_a = _signal(case, suffix, kind, a)
    src_b = _signal(case, suffix, kind, b)
    if variant in SCALED:
        src_a = src_a >> max(1, math.ceil(math.log2(min(a, b))))
    return {"pSrcA": src_a, "pSrcB": src_b}


def _scratch(arrays, variant, a, b, names):
    if not variant.startswith(("opt", "fast_opt")):
        return
    sizes = (max(a, b) + 2 * min(a, b) - 2, min(a, b))
    for name, size in zip(names, sizes):
        arrays[name] = np.zeros(max(size, 1), dtype=np.int16)


def _check_excluded(case):
    if case.name in EXCLUDED:
        raise PackError(f"{case.name}: excluded, {EXCLUDED[case.name]}")


def conv(case):
    _check_excluded(case)
    variant, suffix = _variant(case.entry, "arm_conv_", CONV)
    a, b = _lengths(case)
    arrays = _inputs(case, variant, suffix, a, b)
    _scratch(arrays, variant, a, b, ("pScratch1", "pScratch2"))
    return CaseSpec(arrays=arrays, output="pDst", output_count=a + b - 1,
                    scalars={"srcALen": a, "srcBLen": b})


def conv_partial(case):
    _check_excluded(case)
    variant, suffix = _variant(case.entry, "arm_conv_partial_", CONV)
    a, b = _lengths(case)
    full = a + b - 1
    window = case.values.get("window")
    if window == "start":
        first, points = 0, min(3, full)
    elif window == "middle":
        first, points = full // 3, max(1, full // 3)
    elif window == "end":
        first, points = full - min(2, full), min(2, full)
    elif window == "past_end":
        first, points = full - 1, 2
    else:
        raise PackError(f"{case.name}: window must be one of {WINDOWS + ('past_end',)}, got {window!r}")
    arrays = _inputs(case, variant, suffix, a, b)
    _scratch(arrays, variant, a, b, ("pScratch1", "pScratch2"))
    return CaseSpec(arrays=arrays, output="pDst", output_count=first + points,
                    scalars={"srcALen": a, "srcBLen": b, "firstIndex": first, "numPoints": points})


def correlate(case):
    _check_excluded(case)
    variant, suffix = _variant(case.entry, "arm_correlate_", CORRELATE)
    a, b = _lengths(case)
    if variant in UNWRITTEN_PADDING and a != b:
        raise PackError(f"{case.name}: {case.entry} leaves the padding of unequal lengths unwritten (excluded)")
    arrays = _inputs(case, variant, suffix, a, b)
    names = ("pScratch",) if variant in ("opt_q15", "fast_opt_q15") else ("pScratch1", "pScratch2")
    _scratch(arrays, variant, a, b, names)
    return CaseSpec(arrays=arrays, output="pDst", output_count=2 * max(a, b) - 1,
                    scalars={"srcALen": a, "srcBLen": b})


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    files = {}

    def add(stem, name, entry, **params):
        if entry in functions and name not in EXCLUDED:
            files.setdefault(f"{FAMILY}/{stem}.yaml", []).append(bm._doc(name, entry, **params))

    for variant in CONV:
        suffix = variant.rsplit("_", 1)[-1]
        kinds = FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS
        for kind in kinds:
            for a, b in PAIRS:
                add("conv", f"conv_{variant}_a{a}_b{b}_{kind}", f"arm_conv_{variant}", a=a, b=b, values=kind)
            for a, b in PARTIAL_PAIRS:
                for window in WINDOWS:
                    add("conv_partial", f"conv_partial_{variant}_a{a}_b{b}_{window}_{kind}",
                        f"arm_conv_partial_{variant}", a=a, b=b, window=window, values=kind)
        if variant.startswith(("opt", "fast_opt")):
            continue
        doc = bm._doc(f"conv_partial_{variant}_a7_b3_past_end", f"arm_conv_partial_{variant}", a=7, b=3,
                      window="past_end", values=kinds[0])
        doc["expected_status"] = "ARM_MATH_ARGUMENT_ERROR"
        if doc["entry"] in functions:
            files.setdefault(f"{FAMILY}/conv_partial.yaml", []).append(doc)
    for variant in CORRELATE:
        suffix = variant.rsplit("_", 1)[-1]
        for kind in FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS:
            for a, b in PAIRS:
                if variant in UNWRITTEN_PADDING and a != b:
                    continue
                add("correlate", f"correlate_{variant}_a{a}_b{b}_{kind}", f"arm_correlate_{variant}", a=a, b=b,
                    values=kind)
    return files


def register(pack):
    pack.generator("filtering_conv.conv", conv, entries=[f"arm_conv_{v}" for v in CONV])
    pack.generator("filtering_conv.conv_partial", conv_partial, entries=[f"arm_conv_partial_{v}" for v in CONV])
    pack.generator("filtering_conv.correlate", correlate, entries=[f"arm_correlate_{v}" for v in CORRELATE])
    pack.descriptor_source(descriptors)
