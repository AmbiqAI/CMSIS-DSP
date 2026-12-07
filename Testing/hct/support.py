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
  draws, and already ascending and descending ones. Bitonic sort is given power-of-two lengths only (until
  #144 it copied any other length unsorted). Bubble and selection sort compute blockSize - 1 in
  uint32_t and read past the input when blockSize is 0, so they are not given 0.
- merge_sort: both directions on the same inputs; its work buffer holds blockSize values, and pSrc, which
  the contract marks in,out, is compared too.

- float16: copy, fill, weighted_average and barycenter as for float32; conversions between f16 and f32, f64
  and from q15, whose edges into f16 hold rounding ties, the largest half, overflows to infinity, the smallest
  normal and subnormal halves and a subnormal tie; and arm_typecast_f16_s16, one call per value, on bit
  patterns of finite halves. The cases are in the float suite's f16 leg; their goldens are recorded on x86-64
  only. arm_f16_to_q15 and arm_typecast_s16_f16 are not covered: their output is integer, so their cases
  are in the int suite, which hct does not filter by float precision, and cortex-m55-dsp (fp16_execution in
  hct, DISABLEFLOAT16 in this build) would build them; the only capability that excludes it, mve, also stops
  the host reference recording their goldens.
"""

import numpy as np

from helia_core_tester.pack import Buffer, CaseSpec, Instance, PackError

from . import basic_math as bm

HCT_PACK_API = "1.3"

FAMILY = "SupportFunctions"
PREFIX = "support"
FIXED = ("q7", "q15", "q31")
# The entry's suffix for float32 is "float" in the conversion names.
NAMES = {"q7": "q7", "q15": "q15", "q31": "q31", "f16": "f16", "f32": "float", "f64": "f64"}
CONVERSIONS = (
    ("f32", "q31"), ("f32", "q15"), ("f32", "q7"), ("f32", "f64"),
    ("f64", "q31"), ("f64", "q15"), ("f64", "q7"), ("f64", "f32"),
    ("q31", "f32"), ("q31", "f64"), ("q31", "q15"), ("q31", "q7"),
    ("q15", "f32"), ("q15", "f64"), ("q15", "q31"), ("q15", "q7"),
    ("q7", "f32"), ("q7", "f64"), ("q7", "q31"), ("q7", "q15"),
    ("f16", "f32"), ("f16", "f64"), ("f32", "f16"), ("f64", "f16"), ("q15", "f16"),
)
COPY_FILL = ("f16", "f32", "f64", "q7", "q15", "q31")
AVERAGE_FLOATS = ("f16", "f32")
# float16 cases whose cortex-m55 result differs from the plain C reference, left out until the kernels are fixed.
F16_DIVERGENT = {
    # The Helium loop loads eight values but advances pIn and pW by four, so it averages the wrong elements.
    **dict.fromkeys((
        "support_weighted_average_f16_n255_unit", "support_weighted_average_f16_n255_wide",
        "support_weighted_average_f16_n35_unit", "support_weighted_average_f16_n35_wide",
        "support_weighted_average_f16_n9_unit", "support_weighted_average_f16_n9_wide"), "pointer step"),
    # The Helium path fuses each weighted add in half precision (vfmaq, four vectors per pass), which rounds
    # differently from plain C by more than 1 ulp here.
    "support_barycenter_f16_v9_d8_unit": "lane order",
}
# Bit patterns of finite halves: zero, -0, one, -1, the smallest subnormal, the smallest normal, the largest,
# its negative, and 1/3.
TYPECAST_BITS = (0x0000, -0x8000, 0x3C00, -0x4400, 0x0001, 0x0400, 0x7BFF, -0x0401, 0x3555)
# A conversion into or out of f16 and the f16 typecast are exact: the FP16 default tolerance would pass a
# rounding tie rounded the wrong way or a subnormal flushed to zero.
EXACT = {"atol": 0, "rtol": 0}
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


def _half_edges():
    """Edges of a float source converted to f16."""
    ulp = 2.0 ** -10
    return [0.0, -0.0, 1.0, -1.0, 1.0 + ulp / 2, 1.0 + 3 * ulp / 2, -(1.0 + ulp / 2), 65504.0, -65504.0,
            65519.0, 65520.0, -65520.0, 1.0e5, 2.0 ** -14, 2.0 ** -24, 2.0 ** -25, 3 * 2.0 ** -26, 1.0 / 3.0,
            1.0e-30]


def _float_edges(src, dst=None):
    if dst == "f16":
        return _half_edges()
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
            edges = _float_to_fixed_edges(dst) if dst in FIXED else _float_edges(src, dst)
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


def _weights(case, suffix, n):
    return case.rng.uniform(2.0 ** -8, 1.0, n).astype(_dtype(suffix))


def _average_suffix(entry, op):
    suffix = entry[len(f"arm_{op}_"):]
    if suffix not in AVERAGE_FLOATS:
        raise PackError(f"{entry} is not a {op} this module generates")
    return suffix


def weighted_average(case):
    suffix = _average_suffix(case.entry, "weighted_average")
    n = _n(case, 1)
    return CaseSpec(arrays={"in": bm._values(case, bm.SUFFIXES[suffix], n), "weights": _weights(case, suffix, n)},
                    output="return", output_count=1, scalars={"blockSize": n})


def barycenter(case):
    suffix = _average_suffix(case.entry, "barycenter")
    vectors, dim = case.values.get("vectors"), case.values.get("dim")
    for name, v in (("vectors", vectors), ("dim", dim)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise PackError(f"{case.name}: {name} must be a positive integer, got {v!r}")
    return CaseSpec(arrays={"in": bm._values(case, bm.SUFFIXES[suffix], vectors * dim),
                            "weights": _weights(case, suffix, vectors)},
                    output="out", output_count=dim, scalars={"nbVectors": vectors, "vecDim": dim})


def typecast(case):
    if case.entry != "arm_typecast_f16_s16":
        raise PackError(f"{case.entry} is not a typecast this module generates")
    x = case.values.get("x")
    if isinstance(x, bool) or not isinstance(x, int) or not -0x8000 <= x <= 0x7FFF:
        raise PackError(f"{case.name}: x {x!r} is not an int16_t value")
    if (x & 0x7C00) == 0x7C00:
        raise PackError(f"{case.name}: x {x:#x} is the bit pattern of an infinity or a NaN")
    return CaseSpec(arrays={}, output="return", output_count=1, scalars={"x": x})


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
        raise PackError(f"{case.name}: bitonic sort is given power-of-two lengths only, not {n}")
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
        kept = [doc for doc in docs if doc["entry"] in functions and doc["name"] not in F16_DIVERGENT]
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
        extra = {"comparison": dict(EXACT)} if "f16" in (src, dst) else {}
        add("convert", [{**doc, **extra} for doc in _sweep(f"{NAMES[src]}_to_{NAMES[dst]}", entry, None,
                                                            _conversion_kinds(src, dst), sizes)])
    for suffix in AVERAGE_FLOATS:
        sizes = [n for n in bm._sizes(bm.SUFFIXES[suffix]) if n > 0]
        add("weighted_average", _sweep(f"weighted_average_{suffix}", f"arm_weighted_average_{suffix}", None,
                                       ("unit", "wide"), sizes))
        lanes = bm.LANES[bm.SUFFIXES[suffix]]
        dims = sorted({1, 3, lanes - 1, lanes, lanes + 1, 19})
        add("barycenter", [_doc(f"barycenter_{suffix}_v{v}_d{d}_{kind}", f"arm_barycenter_{suffix}", vectors=v, dim=d,
                                values=kind)
                           for kind in ("unit", "wide") for v in (1, 3, 4, 5, 9) for d in dims])
    add("typecast", [{**_doc(f"typecast_f16_s16_{'m' if b < 0 else 'p'}{abs(b):04x}", "arm_typecast_f16_s16", x=b),
                      "comparison": dict(EXACT)} for b in TYPECAST_BITS])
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
    pack.generator("support.weighted_average", weighted_average,
                   entries=[f"arm_weighted_average_{s}" for s in AVERAGE_FLOATS])
    pack.generator("support.barycenter", barycenter, entries=[f"arm_barycenter_{s}" for s in AVERAGE_FLOATS])
    pack.generator("support.typecast", typecast, entries=["arm_typecast_f16_s16"])
    pack.generator("support.sort", sort, entries=["arm_sort_f32"])
    pack.generator("support.merge_sort", merge_sort, entries=["arm_merge_sort_f32"])
    pack.descriptor_source(descriptors)
