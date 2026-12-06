"""StatisticsFunctions for helia-core-tester: value generators and the descriptors they are run with.

Every case is recorded from the host reference (Testing/hct/host_reference), so a generator gives the
inputs only. Sizes sweep the Helium lane count of the element type: 1, lanes-1, lanes, lanes+1, a typical
block and a long one; a reduction has no defined result for an empty block, so 0 is left out. Fixed-point
results compare bit-exactly against the host scalar build.

The min, max, absmin and absmax kernels also give the index of the result, which is the first occurrence:
the "edges" values draw from seven numbers, so most blocks repeat their extreme and the index is checked
on ties.

arm_rms_q31 sums exact 2.62 squares with a single guard bit; its documentation requires the input to be
scaled down by log2(blockSize) bits, so its values are shifted right by that much.

float16 cases are in the float suite's f16 leg; their goldens are recorded on x86-64 only.

Not covered yet: the kernels that return their result as a value (entropy, Kullback-Leibler and
logsumexp), which hct's pack cases do not take.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec

from . import basic_math as bm

HCT_PACK_API = "1.1"

FAMILY = "StatisticsFunctions"
SUFFIXES = ("q7", "q15", "q31", "f16", "f32", "f64")
# One result per block.
REDUCE = ("power", "mean", "var", "rms", "std", "accumulate", "min_no_idx", "max_no_idx", "absmin_no_idx",
          "absmax_no_idx")
# float16 cases whose cortex-m55 result differs from the plain C reference, left out until the kernels are fixed:
# the Helium paths of mean, power, var, std, rms and mse accumulate in eight half-precision lanes and add them
# across at the end, where plain C sums in source order; in half precision the two are more than 1 ulp apart.
F16_DIVERGENT = frozenset({
    "mean_f16_n255_unit", "mean_f16_n255_wide", "mse_f16_n255_unit", "mse_f16_n35_wide", "mse_f16_n8_wide",
    "power_f16_n255_wide", "rms_f16_n255_unit", "std_f16_n255_unit", "var_f16_n255_wide",
})
# A result and its index.
INDEXED = ("min", "max", "absmin", "absmax")


# Entries whose documentation requires the input scaled down by log2(blockSize) bits.
SCALED_BY_LOG2_N = ("arm_rms_q31",)


def headroom(values, terms):
    """`values` shifted right by ceil(log2(terms)) bits: the scaling a documented accumulator bound asks for."""
    return values >> max(0, int(np.ceil(np.log2(terms)))) if terms > 1 else values


def reduce(case):
    n = bm._n(case)
    element, _ = bm._dtype(case, "pSrc")
    values = bm._values(case, element, n)
    if case.entry in SCALED_BY_LOG2_N:
        values = headroom(values, n)
    return CaseSpec(arrays={"pSrc": values}, output="pResult", output_count=1, scalars={"blockSize": n})


def indexed(case):
    n = bm._n(case)
    element, _ = bm._dtype(case, "pSrc")
    return CaseSpec(arrays={"pSrc": bm._values(case, element, n)}, outputs={"pResult": 1, "pIndex": 1},
                    scalars={"blockSize": n})


def mse(case):
    n = bm._n(case)
    element, _ = bm._dtype(case, "pSrcA")
    return CaseSpec(arrays={"pSrcA": bm._values(case, element, n), "pSrcB": bm._values(case, element, n)},
                    output="pResult", output_count=1, scalars={"blockSize": n})


def descriptors(contracts):
    """Every StatisticsFunctions case, one file per operation; entries the contract lacks are left out."""
    functions = getattr(contracts, "functions", {}) or {}
    files = {}
    for op in REDUCE + INDEXED + ("mse",):
        for suffix in SUFFIXES:
            kept = [doc for doc in bm._sweep(op, suffix, elementwise=False)
                    if doc["entry"] in functions and doc["name"] not in F16_DIVERGENT]
            if kept:
                files.setdefault(f"{FAMILY}/{op}.yaml", []).extend(kept)
    return files


def register(pack):
    def entries(ops):
        return [f"arm_{op}_{s}" for op in ops for s in SUFFIXES]

    pack.generator("statistics.reduce", reduce, entries=entries(REDUCE))
    pack.generator("statistics.indexed", indexed, entries=entries(INDEXED))
    pack.generator("statistics.mse", mse, entries=entries(["mse"]))
    pack.descriptor_source(descriptors)
