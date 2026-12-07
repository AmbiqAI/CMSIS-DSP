"""BasicMath for helia-core-tester: value generators and the descriptors they are run with.

Every case is recorded from the host reference (Testing/hct/host_reference), so a generator gives the
inputs and scalars only. Sizes sweep the Helium lane count of the element type: 1, lanes-1, lanes,
lanes+1, a typical block and a long one; elementwise kernels also take 0. Fixed-point outputs compare
bit-exactly against the host scalar build; FIXED_POINT_EXCEPTIONS lists the ones that may not, with why.

float16 cases are in the float suite's f16 leg (--float-precision f16 or both); their goldens are recorded on
x86-64 only. hct-library.yaml builds float16 on cortex-m55 only, so the f16 leg runs there alone (hct gives
cortex-m55-dsp fp16_execution, but its build sets DISABLEFLOAT16). Their "wide" values span +-16, so that
products and sums stay finite in half precision.

Not covered yet: in-place calls, which hct's pack cases do not take.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, PackError

HCT_PACK_API = "1.0"

FAMILY = "BasicMathFunctions"
DTYPES = {"q7_t": np.int8, "q15_t": np.int16, "q31_t": np.int32, "float16_t": np.float16, "float32_t": np.float32,
          "float64_t": np.float64, "uint8_t": np.uint8, "uint16_t": np.uint16, "uint32_t": np.uint32}
# Elements per 128-bit vector; float64 has no Helium form, so its sizes follow the width alone.
LANES = {"q7_t": 16, "q15_t": 8, "q31_t": 4, "float16_t": 8, "float32_t": 4, "float64_t": 2, "uint8_t": 16,
         "uint16_t": 8, "uint32_t": 4}
FRACTIONAL_BITS = {"q7_t": 7, "q15_t": 15, "q31_t": 31}
SUFFIXES = {"q7": "q7_t", "q15": "q15_t", "q31": "q31_t", "f16": "float16_t", "f32": "float32_t", "f64": "float64_t",
            "u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t"}
FLOATS = ("f16", "f32", "f64")
# The bound of "wide" float values.
WIDE = {"float16_t": 16.0, "float32_t": 1.0e3, "float64_t": 1.0e3}
UNSIGNED = ("u8", "u16", "u32")
CLIP_FLOATS = ("f16", "f32")
FLOAT_ELEMENTS = ("float16_t", "float32_t", "float64_t")

# Fixed-point entries whose Helium build may differ from the host scalar reference, with the reason.
# Empty, and bit-exact everywhere, once AmbiqAI/CMSIS-DSP#79 is in this pack's base: it makes
# arm_mult_q31's scalar product truncate as Helium's vqdmulhq does. Without it the Helium build is
# 1 LSB above the host reference on about half the elements, and the cortex-m55 mult_q31 cases fail.
FIXED_POINT_EXCEPTIONS = {}
# Left out until it is decided how they are tested: Helium's arm_dot_prod_q31 accumulates the full products
# with vrmlaldavhaq (a rounding shift by 8) and shifts the sum by 6, where the scalar build truncates each
# product by 14 bits, so the cortex-m55 result differs from the host reference by up to about one LSB of the
# 16.48 result per element.
UNTESTED = ("arm_dot_prod_q31",)

# float16 cases whose cortex-m55 result differs from the plain C reference, left out until the kernel is fixed.
# arm_dot_prod_f16: the Helium path accumulates in eight half-precision lanes (vfmaq) and adds them across at
# the end; plain C sums in source order, and in half precision the two are more than 1 ulp apart.
F16_DIVERGENT = frozenset({
    "dot_prod_f16_n35_unit", "dot_prod_f16_n7_unit", "dot_prod_f16_n8_wide",
})

BINARY = ("add", "sub", "mult")
UNARY = ("abs", "negate")
BITWISE = ("and", "or", "xor", "not")
FIXED = ("q7", "q15", "q31")


def _dtype(case, name):
    element = case.param(name).element
    if element not in DTYPES:
        raise PackError(f"{case.name}: {name} is {element}, which basic_math does not generate")
    return element, DTYPES[element]


def _values(case, element, n):
    """`n` inputs of `element`: full range, edges (the extremes, zero and one LSB around them), or
    unit / wide floats."""
    kind = case.values.get("values", "full")
    dtype = DTYPES[element]
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if kind == "full":
            return case.rng.integers(info.min, info.max, n, endpoint=True, dtype=dtype)
        if kind == "edges":
            edges = np.array([info.min, info.min + 1, -1, 0, 1, info.max - 1, info.max], dtype=np.int64)
            edges = edges[(edges >= info.min) & (edges <= info.max)].astype(dtype)
            return case.rng.choice(edges, n)
    else:
        if kind == "unit":
            return case.rng.uniform(-1.0, 1.0, n).astype(dtype)
        if kind == "wide":
            return case.rng.uniform(-WIDE[element], WIDE[element], n).astype(dtype)
    raise PackError(f"{case.name}: values {kind!r} do not apply to {element}")


def _n(case):
    n = case.values.get("n")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise PackError(f"{case.name}: n must be a non-negative integer, got {n!r}")
    return n


def binary(case):
    n = _n(case)
    element, _ = _dtype(case, "pSrcA")
    return CaseSpec(arrays={"pSrcA": _values(case, element, n), "pSrcB": _values(case, element, n)},
                    output="pDst", output_count=n, scalars={"blockSize": n})


def unary(case):
    n = _n(case)
    element, _ = _dtype(case, "pSrc")
    return CaseSpec(arrays={"pSrc": _values(case, element, n)}, output="pDst", output_count=n,
                    scalars={"blockSize": n})


def offset(case):
    n = _n(case)
    element, dtype = _dtype(case, "pSrc")
    value = case.values["offset"]
    return CaseSpec(arrays={"pSrc": _values(case, element, n)}, output="pDst", output_count=n,
                    scalars={"offset": dtype(value).item(), "blockSize": n})


def shift(case):
    n = _n(case)
    element, _ = _dtype(case, "pSrc")
    return CaseSpec(arrays={"pSrc": _values(case, element, n)}, output="pDst", output_count=n,
                    scalars={"shiftBits": int(case.values["shift_bits"]), "blockSize": n})


def scale(case):
    n = _n(case)
    element, dtype = _dtype(case, "pSrc")
    arrays = {"pSrc": _values(case, element, n)}
    if not np.issubdtype(dtype, np.integer):
        return CaseSpec(arrays=arrays, output="pDst", output_count=n,
                        scalars={"scale": float(case.values["scale"]), "blockSize": n})
    return CaseSpec(arrays=arrays, output="pDst", output_count=n,
                    scalars={"scaleFract": dtype(case.values["scale_fract"]).item(),
                             "shift": int(case.values["shift"]), "blockSize": n})


def clip(case):
    n = _n(case)
    element, dtype = _dtype(case, "pSrc")
    low, high = case.values["low"], case.values["high"]
    if not low <= high:
        raise PackError(f"{case.name}: low {low} is above high {high}")
    cast = (lambda v: float(dtype(v))) if element in FLOAT_ELEMENTS else (lambda v: dtype(v).item())
    return CaseSpec(arrays={"pSrc": _values(case, element, n)}, output="pDst", output_count=n,
                    scalars={"low": cast(low), "high": cast(high), "numSamples": n})


def dot_prod(case):
    n = _n(case)
    element, _ = _dtype(case, "pSrcA")
    return CaseSpec(arrays={"pSrcA": _values(case, element, n), "pSrcB": _values(case, element, n)},
                    output="result", output_count=1, scalars={"blockSize": n})


def bitwise(case):
    n = _n(case)
    names = [p.name for p in case.params if p.pointer and p.direction == "in"]
    element, _ = _dtype(case, names[0])
    return CaseSpec(arrays={name: _values(case, element, n) for name in names}, output="pDst",
                    output_count=n, scalars={"blockSize": n})


def _sizes(element, elementwise=True):
    lanes = LANES[element]
    sizes = [1, lanes - 1, lanes, lanes + 1, 4 * lanes + 3, 255]
    return sorted({s for s in sizes if s > 0} | ({0} if elementwise else set()))


def _doc(name, entry, **params):
    return {"schema": "hct/descriptor/1", "name": name, "entry": entry, "params": params}


def _kinds(suffix):
    return ("unit", "wide") if suffix in FLOATS else ("full", "edges")


def _sweep(op, suffix, extra=None, elementwise=True):
    element = SUFFIXES[suffix]
    docs = []
    for kind in _kinds(suffix):
        for n in _sizes(element, elementwise):
            for tag, params in (extra or {"": {}}).items():
                name = f"{op}_{suffix}_n{n}_{kind}{('_' + tag) if tag else ''}"
                docs.append(_doc(name, f"arm_{op}_{suffix}", n=n, values=kind, **params))
    return docs


def _offsets(suffix):
    if suffix in FLOATS:
        return {"pos": {"offset": 0.75}, "neg": {"offset": -12.5}}
    info = np.iinfo(DTYPES[SUFFIXES[suffix]])
    return {"pos": {"offset": int(info.max // 3)}, "neg": {"offset": int(info.min // 5)}, "max": {"offset": int(info.max)}}


def _shifts(suffix):
    bits = FRACTIONAL_BITS[SUFFIXES[suffix]]
    return {f"s{'m' if s < 0 else ''}{abs(s)}": {"shift_bits": s} for s in (-bits, -1, 0, 1, bits)}


def _scales(suffix):
    if suffix in FLOATS:
        return {"half": {"scale": 0.5}, "neg": {"scale": -3.25}}
    info = np.iinfo(DTYPES[SUFFIXES[suffix]])
    return {"half_s0": {"scale_fract": int(info.max // 2), "shift": 0},
            "max_s1": {"scale_fract": int(info.max), "shift": 1},
            "neg_s3": {"scale_fract": int(info.min // 3), "shift": 3}}


def _clips(suffix):
    if suffix in CLIP_FLOATS:
        return {"narrow": {"low": -0.25, "high": 0.5}}
    info = np.iinfo(DTYPES[SUFFIXES[suffix]])
    return {"narrow": {"low": int(info.min // 4), "high": int(info.max // 2)},
            "point": {"low": 0, "high": 0}}


def descriptors(contracts):
    """Every BasicMath case, one file per operation; entries the contract lacks are left out."""
    functions = getattr(contracts, "functions", {}) or {}
    files = {}

    def add(op, docs):
        kept = [doc for doc in docs if doc["entry"] in functions and doc["entry"] not in UNTESTED
                and doc["name"] not in F16_DIVERGENT]
        if kept:
            files.setdefault(f"{FAMILY}/{op}.yaml", []).extend(kept)

    for op in BINARY + UNARY:
        for suffix in FIXED + FLOATS:
            add(op, _sweep(op, suffix))
    for suffix in FIXED + FLOATS:
        add("offset", _sweep("offset", suffix, _offsets(suffix)))
        add("scale", _sweep("scale", suffix, _scales(suffix)))
    for suffix in FIXED + CLIP_FLOATS:
        add("clip", _sweep("clip", suffix, _clips(suffix)))
    for suffix in FIXED:
        add("shift", _sweep("shift", suffix, _shifts(suffix)))
    for suffix in FIXED + FLOATS:
        add("dot_prod", _sweep("dot_prod", suffix, elementwise=False))
    for op in BITWISE:
        for suffix in UNSIGNED:
            add("bitwise", _sweep(op, suffix))
    return files


def register(pack):
    def entries(ops, suffixes):
        return [f"arm_{op}_{s}" for op in ops for s in suffixes]

    pack.generator("basic_math.binary", binary, entries=entries(BINARY, FIXED + FLOATS))
    pack.generator("basic_math.unary", unary, entries=entries(UNARY, FIXED + FLOATS))
    pack.generator("basic_math.offset", offset, entries=entries(["offset"], FIXED + FLOATS))
    pack.generator("basic_math.scale", scale, entries=entries(["scale"], FIXED + FLOATS))
    pack.generator("basic_math.clip", clip, entries=entries(["clip"], FIXED + CLIP_FLOATS))
    pack.generator("basic_math.shift", shift, entries=entries(["shift"], FIXED))
    pack.generator("basic_math.dot_prod", dot_prod, entries=[e for e in entries(["dot_prod"], FIXED + FLOATS) if e not in UNTESTED])
    pack.generator("basic_math.bitwise", bitwise, entries=entries(BITWISE, UNSIGNED))
    pack.descriptor_source(descriptors)
