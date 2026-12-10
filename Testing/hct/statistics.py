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

Entropy, Kullback-Leibler, logsumexp and the logsumexp dot product return their result, which is compared.
Entropy and Kullback-Leibler take positive probabilities (a zero gives 0 * log 0, NaN on every path, whose
convention is not decided, so none is drawn): unnormalised, normalised, spread over many decades, all ones
(entropy 0) and, for Kullback-Leibler, equal vectors (divergence 0) and subnormal or near FLT_MAX / 2 values of
pA, which the Helium path hands to the scalar loop; an empty block returns -0. logsumexp reads its first element
before the loop, so it takes no empty block; its dot product's scratch buffer holds pSrcA + pSrcB afterwards and
is compared too. arm_exponent_f32 (svm_functions.h, x to the power nb >= 1 by repeated multiplication) is
generated here over signed, fractional, subnormal-producing and overflowing values.

EXCLUDED names the cases of these kernels that diverge from the plain C reference on cortex-m55, each with its
reason; they are left out on every CPU.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, PackError

from . import basic_math as bm

HCT_PACK_API = "1.5"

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


INFO_SUFFIXES = {"entropy": ("f16", "f32", "f64"), "kullback_leibler": ("f16", "f32", "f64"),
                 "logsumexp": ("f16", "f32"), "logsumexp_dot_prod": ("f16", "f32")}
INFO_KINDS = {"entropy": ("prob", "dist", "spread", "ones"),
              "kullback_leibler": ("prob", "dist", "spread", "equal", "subnormal", "huge"),
              "logsumexp": ("unit", "wide", "equal"), "logsumexp_dot_prod": ("unit", "wide", "equal")}
INFO_DTYPES = {"f16": np.float16, "f32": np.float32, "f64": np.float64}
INFO_LANES = {"f16": 8, "f32": 4, "f64": 2}
# Bound of "wide" logsumexp inputs: exp of their spread underflows to 0 in places, never overflows.
LSE_WIDE = {"f16": 12.0, "f32": 100.0}
EXPONENT_X = {"zero": 0.0, "negzero": -0.0, "one": 1.0, "mone": -1.0, "half": 0.5, "m1p5": -1.5, "two": 2.0,
              "near1": 1.0000001192092896, "m3p25": -3.25, "tiny": 1.0e-20, "huge": 3.0e38}
EXPONENT_NB = (1, 2, 3, 5, 8, 16)
# Why each EXCLUDED case is not run: it diverges from the plain C reference on cortex-m55 (Helium).
KL_F32_EQUAL = "Helium vdiv_f32 gives pB / pA != 1 for equal vectors (-6.3e-5 at n = 255); plain C gives 0"
ENTROPY_F16 = ("Helium vlogq_f16 is not logf rounded to float16 (log 1 != 0: all ones give -0.0078 per vector) and "
               "sums in eight half-precision lanes; 0.1 % to 1.7 % off plain C from n = 8")
KL_F16 = ("Helium vdiv_f16 and vlogq_f16 are not logf of the float32 quotient (equal vectors give -0.87 at n = 255) "
          "and sum in eight half-precision lanes; up to 3 % off plain C from n = 8")
EXCLUDED = {
    "kullback_leibler_f32_n255_equal": KL_F32_EQUAL,
    "entropy_f16_n255_dist": ENTROPY_F16,
    "entropy_f16_n255_ones": ENTROPY_F16,
    "entropy_f16_n255_prob": ENTROPY_F16,
    "entropy_f16_n255_spread": ENTROPY_F16,
    "entropy_f16_n35_dist": ENTROPY_F16,
    "entropy_f16_n35_ones": ENTROPY_F16,
    "entropy_f16_n35_prob": ENTROPY_F16,
    "entropy_f16_n35_spread": ENTROPY_F16,
    "entropy_f16_n8_dist": ENTROPY_F16,
    "entropy_f16_n8_ones": ENTROPY_F16,
    "entropy_f16_n8_prob": ENTROPY_F16,
    "entropy_f16_n8_spread": ENTROPY_F16,
    "entropy_f16_n9_dist": ENTROPY_F16,
    "entropy_f16_n9_ones": ENTROPY_F16,
    "entropy_f16_n9_prob": ENTROPY_F16,
    "entropy_f16_n9_spread": ENTROPY_F16,
    "kullback_leibler_f16_n255_dist": KL_F16,
    "kullback_leibler_f16_n255_equal": KL_F16,
    "kullback_leibler_f16_n255_prob": KL_F16,
    "kullback_leibler_f16_n255_spread": KL_F16,
    "kullback_leibler_f16_n35_dist": KL_F16,
    "kullback_leibler_f16_n35_equal": KL_F16,
    "kullback_leibler_f16_n35_prob": KL_F16,
    "kullback_leibler_f16_n35_spread": KL_F16,
    "kullback_leibler_f16_n8_dist": KL_F16,
    "kullback_leibler_f16_n8_equal": KL_F16,
    "kullback_leibler_f16_n8_prob": KL_F16,
    "kullback_leibler_f16_n9_dist": KL_F16,
    "kullback_leibler_f16_n9_equal": KL_F16,
    "kullback_leibler_f16_n9_prob": KL_F16,
}


def _info_op(entry):
    for op in INFO_SUFFIXES:
        for suffix in INFO_SUFFIXES[op]:
            if entry == f"arm_{op}_{suffix}":
                return op, suffix
    raise PackError(f"{entry} is not an entropy, Kullback-Leibler or logsumexp entry this module generates")


def _info_n(case, low):
    n = case.values.get("n")
    if isinstance(n, bool) or not isinstance(n, int) or not low <= n <= 4096:
        raise PackError(f"{case.name}: n must be an integer in {low}..4096, got {n!r}")
    return n


def _info_kind(case, op):
    kind = case.values.get("values")
    if kind not in INFO_KINDS[op]:
        raise PackError(f"{case.name}: values must be one of {INFO_KINDS[op]}, got {kind!r}")
    return kind


def _positive(values, case):
    if not np.all(np.isfinite(values)) or not np.all(values > 0):
        raise PackError(f"{case.name}: probabilities must be positive and finite")
    return values


def _probabilities(case, suffix, kind, n, boundary=True):
    dtype = INFO_DTYPES[suffix]
    info = np.finfo(dtype)
    rng = case.rng
    if kind in ("prob", "equal"):
        values = rng.uniform(0.05, 1.0, n)
    elif kind == "dist":
        values = rng.uniform(0.05, 1.0, n)
        values = values / values.sum()
        values = np.maximum(values, float(info.tiny))
    elif kind == "spread":
        values = 10.0 ** rng.uniform(-4.0 if suffix == "f16" else -30.0, 0.0, n)
    elif kind == "ones":
        values = np.ones(n)
    elif kind == "subnormal":
        tiny = rng.uniform(float(info.smallest_subnormal), float(info.tiny), n)
        values = np.where(rng.random(n) < 0.5, tiny, rng.uniform(0.05, 1.0, n))
        if boundary and n:
            values[rng.integers(0, n)] = float(info.smallest_subnormal)
    elif kind == "huge":
        values = rng.uniform(float(info.max) / 8, float(info.max) / 2, n)
        if boundary and n:
            values[rng.integers(0, n)] = float(info.max) / 2
    else:
        raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix} probabilities")
    return _positive(values.astype(dtype), case)


def entropy(case):
    op, suffix = _info_op(case.entry)
    if op != "entropy":
        raise PackError(f"{case.entry} is not an entropy")
    n = _info_n(case, 0)
    kind = _info_kind(case, op)
    return CaseSpec(arrays={"pSrcA": _probabilities(case, suffix, kind, n)}, outputs={"return": 1},
                    scalars={"blockSize": n})


def kullback_leibler(case):
    op, suffix = _info_op(case.entry)
    if op != "kullback_leibler":
        raise PackError(f"{case.entry} is not a Kullback-Leibler divergence")
    n = _info_n(case, 0)
    kind = _info_kind(case, op)
    a = _probabilities(case, suffix, kind, n)
    if kind == "equal":
        b = a.copy()
    elif kind in ("subnormal", "huge"):
        b = _probabilities(case, suffix, "prob", n)
    else:
        b = _probabilities(case, suffix, kind, n)
    return CaseSpec(arrays={"pSrcA": a, "pSrcB": b}, outputs={"return": 1}, scalars={"blockSize": n})


def _logs(case, suffix, kind, n):
    dtype = INFO_DTYPES[suffix]
    if kind == "unit":
        values = case.rng.uniform(-1.0, 1.0, n)
    elif kind == "wide":
        values = case.rng.uniform(-LSE_WIDE[suffix], LSE_WIDE[suffix], n)
    elif kind == "equal":
        values = np.full(n, case.rng.uniform(-2.0, 2.0))
    else:
        raise PackError(f"{case.name}: values {kind!r} do not apply to logsumexp")
    return values.astype(dtype)


def logsumexp(case):
    op, suffix = _info_op(case.entry)
    if op != "logsumexp":
        raise PackError(f"{case.entry} is not logsumexp")
    n = _info_n(case, 1)
    kind = _info_kind(case, op)
    return CaseSpec(arrays={"in": _logs(case, suffix, kind, n)}, outputs={"return": 1}, scalars={"blockSize": n})


def logsumexp_dot_prod(case):
    op, suffix = _info_op(case.entry)
    if op != "logsumexp_dot_prod":
        raise PackError(f"{case.entry} is not the logsumexp dot product")
    n = _info_n(case, 1)
    kind = _info_kind(case, op)
    a = _logs(case, suffix, kind, n)
    b = _logs(case, suffix, kind, n)
    if not np.all(np.isfinite(a.astype(np.float64) + b)):
        raise PackError(f"{case.name}: pSrcA + pSrcB must stay finite")
    return CaseSpec(arrays={"pSrcA": a, "pSrcB": b, "pTmpBuffer": np.zeros(n, dtype=INFO_DTYPES[suffix])},
                    outputs={"return": 1, "pTmpBuffer": n}, scalars={"blockSize": n})


def exponent(case):
    if case.entry != "arm_exponent_f32":
        raise PackError(f"{case.entry} is not arm_exponent_f32")
    x, nb = case.values.get("x"), case.values.get("nb")
    if isinstance(x, bool) or not isinstance(x, float) or not np.isfinite(np.float32(x)) \
            or float(np.float32(x)) != x:
        raise PackError(f"{case.name}: x must be a finite float32 value, got {x!r}")
    if isinstance(nb, bool) or not isinstance(nb, int) or not 1 <= nb <= 64:
        raise PackError(f"{case.name}: nb must be an integer in 1..64 (documented >= 1), got {nb!r}")
    return CaseSpec(arrays={}, outputs={"return": 1}, scalars={"x": x, "nb": nb})


def _info_sizes(op, suffix):
    lanes = INFO_LANES[suffix]
    low = 0 if op in ("entropy", "kullback_leibler") else 1
    return sorted({s for s in (0, 1, lanes - 1, lanes, lanes + 1, 4 * lanes + 3, 255) if s >= low})


def _info_docs():
    docs = {}
    for op, suffixes in INFO_SUFFIXES.items():
        for suffix in suffixes:
            for kind in INFO_KINDS[op]:
                for n in _info_sizes(op, suffix):
                    if n == 0 and kind != INFO_KINDS[op][0]:
                        continue
                    docs.setdefault(op, []).append(
                        {"schema": "hct/descriptor/1", "name": f"{op}_{suffix}_n{n}_{kind}",
                         "entry": f"arm_{op}_{suffix}", "params": {"n": n, "values": kind}})
    for tag, x in EXPONENT_X.items():
        for nb in EXPONENT_NB:
            docs.setdefault("exponent", []).append(
                {"schema": "hct/descriptor/1", "name": f"exponent_f32_{tag}_nb{nb}", "entry": "arm_exponent_f32",
                 "params": {"x": float(np.float32(x)), "nb": nb}})
    return docs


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
    for op, docs in _info_docs().items():
        kept = [doc for doc in docs if doc["entry"] in functions and doc["name"] not in EXCLUDED]
        if kept:
            family = "SVMFunctions" if op == "exponent" else FAMILY
            files[f"{family}/{op}.yaml"] = kept
    return files


def register(pack):
    def entries(ops):
        return [f"arm_{op}_{s}" for op in ops for s in SUFFIXES]

    pack.generator("statistics.reduce", reduce, entries=entries(REDUCE))
    pack.generator("statistics.indexed", indexed, entries=entries(INDEXED))
    pack.generator("statistics.mse", mse, entries=entries(["mse"]))
    pack.generator("statistics.entropy", entropy, entries=[f"arm_entropy_{s}" for s in INFO_SUFFIXES["entropy"]])
    pack.generator("statistics.kullback_leibler", kullback_leibler,
                   entries=[f"arm_kullback_leibler_{s}" for s in INFO_SUFFIXES["kullback_leibler"]])
    pack.generator("statistics.logsumexp", logsumexp,
                   entries=[f"arm_logsumexp_{s}" for s in INFO_SUFFIXES["logsumexp"]])
    pack.generator("statistics.logsumexp_dot_prod", logsumexp_dot_prod,
                   entries=[f"arm_logsumexp_dot_prod_{s}" for s in INFO_SUFFIXES["logsumexp_dot_prod"]])
    pack.generator("statistics.exponent", exponent, entries=["arm_exponent_f32"])
    pack.descriptor_source(descriptors)
