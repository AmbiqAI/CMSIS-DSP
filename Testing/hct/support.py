"""SupportFunctions for helia-core-tester: value generators and the descriptors they are run with.

Every case is recorded from the host reference (Testing/hct/host_reference), so a generator gives the
inputs only. Fixed-point results compare bit-exactly against the host scalar build. Sizes sweep the Helium
lane count of the element type as basic_math does.

- copy and fill: every size, 0 included; fill takes the extremes, zero and signed zeros as its value.
- Conversions: fixed-point sources take full-range and edge values. A float source converted to fixed point
  takes "unit" and "wide" draws, and "edges": +-full scale, one LSB inside and outside it, values far
  outside (saturation), signed zeros and +-0.5 LSB around zero and around full scale, each with values just
  either side of the half. The kernels truncate unless ARM_MATH_ROUNDING is defined, and the host reference
  is built without it, so the goldens are the truncated ones. f64 to float takes rounding ties, the largest
  float, an overflow to infinity and a subnormal.
- weighted_average and barycenter: positive weights, so the sum they divide by is never zero; their
  documentation names no empty input and an empty one divides zero by zero, so no size is 0.
- sort: every arm_sort_alg in both directions, on inputs with duplicates (signed zeros among them), wide
  draws, and already ascending and descending ones. Bitonic sort sorts power-of-two lengths only (any other
  length is copied unsorted), so it is given those. Bubble and selection sort compute blockSize - 1 in
  uint32_t and read past the input when blockSize is 0, so they are not given 0.
- merge_sort: both directions on the same inputs; its work buffer holds blockSize values, and pSrc, which
  the contract marks in,out, is compared too.

Not covered yet: float16, as its goldens are recorded on x86-64 only.
"""

import numpy as np

from helia_core_tester.pack import Buffer, CaseSpec, Instance, PackError

from . import basic_math as bm

HCT_PACK_API = "1.3"

FAMILY = "SupportFunctions"
PREFIX = "support"
FIXED = ("q7", "q15", "q31")
# The entry's suffix for float32 is "float" in the conversion names.
NAMES = {"q7": "q7", "q15": "q15", "q31": "q31", "f32": "float", "f64": "f64"}
CONVERSIONS = (
    ("f32", "q31"), ("f32", "q15"), ("f32", "q7"), ("f32", "f64"),
    ("f64", "q31"), ("f64", "q15"), ("f64", "q7"), ("f64", "f32"),
    ("q31", "f32"), ("q31", "f64"), ("q31", "q15"), ("q31", "q7"),
    ("q15", "f32"), ("q15", "f64"), ("q15", "q31"), ("q15", "q7"),
    ("q7", "f32"), ("q7", "f64"), ("q7", "q31"), ("q7", "q15"),
)
COPY_FILL = ("f32", "f64", "q7", "q15", "q31")
SORT_ALGS = ("ARM_SORT_BITONIC", "ARM_SORT_BUBBLE", "ARM_SORT_HEAP", "ARM_SORT_INSERTION", "ARM_SORT_QUICK",
             "ARM_SORT_SELECTION")
SORT_DIRS = ("ARM_SORT_ASCENDING", "ARM_SORT_DESCENDING")
SORT_KINDS = ("dups", "wide", "ascending", "descending")
# Algorithms that compute blockSize - 1 unsigned and read past the input when blockSize is 0.
NO_EMPTY = ("ARM_SORT_BUBBLE", "ARM_SORT_SELECTION")


def _conversion_entry(src, dst):
    return f"arm_{NAMES[src]}_to_{NAMES[dst]}"


CONVERSION_ENTRIES = {_conversion_entry(s, d): (s, d) for s, d in CONVERSIONS}


def _dtype(suffix):
    return bm.DTYPES[bm.SUFFIXES[suffix]]


def _n(case, minimum=0):
    n = bm._n(case)
    if n < minimum:
        raise PackError(f"{case.name}: n must be at least {minimum}, got {n}")
    return n


def _tiled(case, edges, n, dtype):
    """`n` values that hold every edge once before any repeats (when n allows), in a seeded order."""
    values = np.resize(np.array(edges, dtype=dtype), n)
    case.rng.shuffle(values)
    return values


def _float_to_fixed_edges(dst):
    bits = bm.FRACTIONAL_BITS[bm.SUFFIXES[dst]]
    lsb = 2.0 ** -bits
    half = lsb / 2
    tiny = lsb * 2.0 ** -12
    top = 1.0 - lsb
    return [0.0, -0.0, 1.0, -1.0, top, -top, 1.0 + lsb, -1.0 - lsb, 2.0, -2.0, 1.0e3, -1.0e3,
            half, -half, half - tiny, -(half - tiny), half + tiny, -(half + tiny),
            3 * half, -3 * half, top - half, -(top - half), top - half + tiny, -(top - half - tiny),
            1.0 - half, -(1.0 - half)]


def _float_edges(src):
    info = np.finfo(_dtype(src))
    if src == "f64":
        f32 = np.finfo(np.float32)
        ulp = 2.0 ** -23
        return [0.0, -0.0, 1.0, -1.0, 1.0 + ulp / 2, 1.0 + 3 * ulp / 2, -(1.0 + ulp / 2), float(f32.max),
                -float(f32.max), float(f32.max) * 2.0, float(f32.tiny), float(f32.tiny) / 8, 1.0 / 3.0, 1.0e-30]
    return [0.0, -0.0, 1.0, -1.0, float(info.max), -float(info.max), float(info.tiny), float(info.tiny) / 8,
            1.0 / 3.0]


def _source_values(case, src, dst, n):
    kind = case.values.get("values", "full")
    dtype = _dtype(src)
    if src in bm.FLOATS:
        if kind == "edges":
            edges = _float_to_fixed_edges(dst) if dst in FIXED else _float_edges(src)
            return _tiled(case, edges, n, dtype)
        if kind == "unit":
            return case.rng.uniform(-1.0, 1.0, n).astype(dtype)
        if kind == "wide":
            return case.rng.uniform(-4.0, 4.0, n).astype(dtype) if dst in FIXED else \
                case.rng.uniform(-1.0e3, 1.0e3, n).astype(dtype)
        raise PackError(f"{case.name}: values {kind!r} do not apply to {src}")
    return bm._values(case, bm.SUFFIXES[src], n)


def convert(case):
    if case.entry not in CONVERSION_ENTRIES:
        raise PackError(f"{case.entry} is not a conversion this module generates")
    src, dst = CONVERSION_ENTRIES[case.entry]
    n = _n(case)
    return CaseSpec(arrays={"pSrc": _source_values(case, src, dst, n)}, output="pDst", output_count=n,
                    scalars={"blockSize": n})


def _suffix(entry, op):
    suffix = entry[len(f"arm_{op}_"):]
    if suffix not in COPY_FILL:
        raise PackError(f"{entry} is not a {op} this module generates")
    return suffix


def copy(case):
    suffix = _suffix(case.entry, "copy")
    n = _n(case)
    return CaseSpec(arrays={"pSrc": bm._values(case, bm.SUFFIXES[suffix], n)}, output="pDst", output_count=n,
                    scalars={"blockSize": n})


def fill(case):
    suffix = _suffix(case.entry, "fill")
    n = _n(case)
    value = case.values.get("value")
    if suffix in bm.FLOATS:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PackError(f"{case.name}: value {value!r} is not a {suffix} value")
        value = float(_dtype(suffix)(value))
    else:
        info = np.iinfo(_dtype(suffix))
        if isinstance(value, bool) or not isinstance(value, int) or not info.min <= value <= info.max:
            raise PackError(f"{case.name}: value {value!r} is not a {suffix} value")
    return CaseSpec(arrays={}, output="pDst", output_count=n, scalars={"value": value, "blockSize": n})


def _weights(case, n):
    return case.rng.uniform(2.0 ** -8, 1.0, n).astype(np.float32)


def weighted_average(case):
    n = _n(case, 1)
    return CaseSpec(arrays={"in": bm._values(case, "float32_t", n), "weights": _weights(case, n)},
                    output="return", output_count=1, scalars={"blockSize": n})


def barycenter(case):
    vectors, dim = case.values.get("vectors"), case.values.get("dim")
    for name, v in (("vectors", vectors), ("dim", dim)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise PackError(f"{case.name}: {name} must be a positive integer, got {v!r}")
    return CaseSpec(arrays={"in": bm._values(case, "float32_t", vectors * dim), "weights": _weights(case, vectors)},
                    output="out", output_count=dim, scalars={"nbVectors": vectors, "vecDim": dim})


def _sort_values(case, n):
    kind = case.values.get("values")
    rng = case.rng
    if kind == "dups":
        pool = np.array([-0.0, 0.0, 1.0, -1.0, 0.5, -2.5, 3.0e3], dtype=np.float32)
        return rng.choice(pool, n)
    values = rng.uniform(-1.0e3, 1.0e3, n).astype(np.float32)
    if kind == "wide":
        return values
    if kind == "ascending":
        return np.sort(values)
    if kind == "descending":
        return np.sort(values)[::-1].copy()
    raise PackError(f"{case.name}: values {kind!r} do not apply to sort")


def _enumerator(case, key, allowed):
    value = case.values.get(key)
    if value not in allowed:
        raise PackError(f"{case.name}: {key} {value!r} is not one of {', '.join(allowed)}")
    return value


def sort(case):
    n = _n(case)
    alg = _enumerator(case, "alg", SORT_ALGS)
    direction = _enumerator(case, "dir", SORT_DIRS)
    if n == 0 and alg in NO_EMPTY:
        raise PackError(f"{case.name}: {alg} reads past an empty input")
    if alg == "ARM_SORT_BITONIC" and n & (n - 1):
        raise PackError(f"{case.name}: bitonic sort sorts power-of-two lengths only, not {n}")
    return CaseSpec(arrays={"pSrc": _sort_values(case, n)}, output="pDst", output_count=n,
                    scalars={"blockSize": n},
                    instances={"S": Instance(init="arm_sort_init_f32", args={"alg": alg, "dir": direction})})


def merge_sort(case):
    n = _n(case)
    direction = _enumerator(case, "dir", SORT_DIRS)
    return CaseSpec(arrays={"pSrc": _sort_values(case, n)}, outputs={"pDst": n, "pSrc": n},
                    scalars={"blockSize": n},
                    instances={"S": Instance(init="arm_merge_sort_init_f32",
                                             args={"dir": direction, "buffer": Buffer(n)})})


def _doc(name, entry, **params):
    return bm._doc(f"{PREFIX}_{name}", entry, **params)


def _sweep(op, entry, element, kinds, sizes=None, **extra):
    return [_doc(f"{op}_n{n}_{kind}", entry, n=n, values=kind, **extra)
            for kind in kinds for n in (sizes or bm._sizes(element))]


def _conversion_kinds(src, dst):
    return ("unit", "wide", "edges") if src in bm.FLOATS else ("full", "edges")


def _fill_values(suffix):
    if suffix in bm.FLOATS:
        info = np.finfo(_dtype(suffix))
        return {"zero": 0.0, "mzero": -0.0, "p1p5": 1.5, "mmax": -float(info.max)}
    info = np.iinfo(_dtype(suffix))
    return {"min": int(info.min), "m1": -1, "zero": 0, "max": int(info.max)}


def _sort_sizes(alg):
    if alg == "ARM_SORT_BITONIC":
        return (0, 1, 2, 4, 8, 16, 32, 64, 256)
    sizes = bm._sizes("float32_t")
    return [n for n in sizes if n > 0] if alg in NO_EMPTY else sizes


def _short(enumerator):
    return enumerator[len("ARM_SORT_"):].lower()


def descriptors(contracts):
    """Every SupportFunctions case, one file per operation; entries the contract lacks are left out."""
    functions = getattr(contracts, "functions", {}) or {}
    files = {}

    def add(stem, docs):
        kept = [doc for doc in docs if doc["entry"] in functions]
        if kept:
            files.setdefault(f"{FAMILY}/{stem}.yaml", []).extend(kept)

    for suffix in COPY_FILL:
        element = bm.SUFFIXES[suffix]
        add("copy", _sweep(f"copy_{suffix}", f"arm_copy_{suffix}", element, bm._kinds(suffix)))
        add("fill", [_doc(f"fill_{suffix}_n{n}_{tag}", f"arm_fill_{suffix}", n=n, value=value)
                     for tag, value in _fill_values(suffix).items() for n in bm._sizes(element)])
    for src, dst in CONVERSIONS:
        entry = _conversion_entry(src, dst)
        # Both element types' lane counts, so the Helium loop over either width and its tail run.
        sizes = sorted(set(bm._sizes(bm.SUFFIXES[src])) | set(bm._sizes(bm.SUFFIXES[dst])))
        add("convert", _sweep(f"{NAMES[src]}_to_{NAMES[dst]}", entry, None, _conversion_kinds(src, dst), sizes))
    sizes = [n for n in bm._sizes("float32_t") if n > 0]
    add("weighted_average", _sweep("weighted_average_f32", "arm_weighted_average_f32", None, ("unit", "wide"),
                                   sizes))
    add("barycenter", [_doc(f"barycenter_f32_v{v}_d{d}_{kind}", "arm_barycenter_f32", vectors=v, dim=d, values=kind)
                       for kind in ("unit", "wide") for v in (1, 3, 4, 5, 9) for d in (1, 3, 4, 5, 19)])
    for alg in SORT_ALGS:
        for direction in SORT_DIRS:
            add("sort", [_doc(f"sort_f32_{_short(alg)}_{_short(direction)}_n{n}_{kind}", "arm_sort_f32",
                              n=n, values=kind, alg=alg, dir=direction)
                         for kind in SORT_KINDS for n in _sort_sizes(alg)])
    for direction in SORT_DIRS:
        add("merge_sort", [_doc(f"merge_sort_f32_{_short(direction)}_n{n}_{kind}", "arm_merge_sort_f32",
                                n=n, values=kind, dir=direction)
                           for kind in SORT_KINDS for n in bm._sizes("float32_t")])
    return files


def register(pack):
    pack.generator("support.copy", copy, entries=[f"arm_copy_{s}" for s in COPY_FILL])
    pack.generator("support.fill", fill, entries=[f"arm_fill_{s}" for s in COPY_FILL])
    pack.generator("support.convert", convert, entries=list(CONVERSION_ENTRIES))
    pack.generator("support.weighted_average", weighted_average, entries=["arm_weighted_average_f32"])
    pack.generator("support.barycenter", barycenter, entries=["arm_barycenter_f32"])
    pack.generator("support.sort", sort, entries=["arm_sort_f32"])
    pack.generator("support.merge_sort", merge_sort, entries=["arm_merge_sort_f32"])
    pack.descriptor_source(descriptors)
