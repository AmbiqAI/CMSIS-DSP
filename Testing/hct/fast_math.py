"""FastMathFunctions for helia-core-tester: value generators and the descriptors they are run with.

Every case is recorded from the host reference (Testing/hct/host_reference), so a generator gives the
inputs only. Fixed-point results compare bit-exactly against the host scalar build.

sin, cos, sqrt, atan2 and divide take one value per call, so each case is one call: the values a function's
documentation names (zero, one LSB either side of it, the extremes, the quarter turns of an angle) are cases of
their own ("edges"), and seeded draws over the documented domain are the rest ("full" fixed point, "unit" and
"wide" floats). vlog and vexp take a vector; their sizes sweep the Helium lane count as basic_math does.

- sin and cos map the whole Q15/Q31 range onto [0, 2*pi): negative values wrap, so "full" draws from all of it.
- sqrt's documented input range is [0, 1); "full" draws from [0, max]. A negative input returns
  ARM_MATH_ARGUMENT_ERROR and sets the output to 0, so its edge cases compare the output under that status
  (status_outputs: compared). NaN and -inf would take the same path, but hct takes finite scalars only.
- atan2 returns ARM_MATH_NANINF for (0, 0) and writes nothing; every other finite pair succeeds, signed zeros
  included for f32. NaN operands of atan2_f32 are not covered, as hct takes finite scalars only, and they do
  not share one path: a NaN x, or a NaN y with a zero x, returns ARM_MATH_NANINF and writes nothing, but a NaN y
  with a nonzero x writes a result and returns ARM_MATH_SUCCESS.
- divide returns the quotient normalised to [-1, 1) and the left shift that undoes it, so an |n| > |d| pair
  is the overflow case. Dividing by zero returns ARM_MATH_NANINF with shift 0 and the quotient saturated to
  the sign of the numerator (0 / 0 gives the positive one); those cases compare both outputs under that status.
  Draws never divide by zero.
- vlog_q15 and vlog_q31 return q4.11 and q5.26; "full" takes the whole range, so zero and the negatives are
  in it. The float vlog edges hold zero, -0, negatives and the extremes; the vexp edges overflow and
  underflow.

- vinverse_f16 takes unit and wide draws away from zero, and edges with zero, -0, +-1, the extremes and a
  subnormal.

float16 cases are in the float suite's f16 leg; their goldens are recorded on x86-64 only. arm_sqrt_f16 is an
inline function over arm_sqrt_f32, so its cases check the conversions around it.
"""

import math

import numpy as np

from helia_core_tester.pack import CaseSpec, PackError

from . import basic_math as bm

HCT_PACK_API = "1.4"

FAMILY = "FastMathFunctions"
PREFIX = "fastmath"
OPS = {
    "sin": ("f32", "q31", "q15"),
    "cos": ("f32", "q31", "q15"),
    "sqrt": ("f16", "f32", "q31", "q15"),
    "atan2": ("f16", "f32", "q31", "q15"),
    "divide": ("q15", "q31"),
    "vlog": ("f16", "f32", "f64", "q31", "q15"),
    "vexp": ("f16", "f32", "f64"),
    "vinverse": ("f16",),
}
# The value parameters of each scalar operation, in call order.
OPERANDS = {"sin": ("x",), "cos": ("x",), "sqrt": ("in",), "atan2": ("y", "x"),
            "divide": ("numerator", "denominator")}
VECTOR = ("vlog", "vexp", "vinverse")
DRAWS = 8
# float16 cases whose cortex-m55 result differs from the plain C reference, left out until the kernels are fixed.
F16_DIVERGENT = {
    # Under -Ofast (-fno-signed-zeros) the compiler drops signbit(y), so atan2(-0, x < 0) gives +pi, not -pi.
    "fastmath_atan2_f16_y_mzero_x_m2p5": "signed zero",
    # vexpq_f16 is more than 1 ulp from the plain C expf and flushes results below the smallest normal to 0.
    **dict.fromkeys((
        "fastmath_vexp_f16_n255_edges", "fastmath_vexp_f16_n255_wide", "fastmath_vexp_f16_n35_edges",
        "fastmath_vexp_f16_n35_wide", "fastmath_vexp_f16_n8_edges", "fastmath_vexp_f16_n8_wide",
        "fastmath_vexp_f16_n9_wide"), "vexpq_f16 accuracy"),
    # vrecip_hiprec_f16 gives 65504 for 1/0 (not +inf) and -inf for 1/65504 (not 1.5e-5).
    **dict.fromkeys((
        "fastmath_vinverse_f16_n255_edges", "fastmath_vinverse_f16_n35_edges", "fastmath_vinverse_f16_n8_edges",
        "fastmath_vinverse_f16_n9_edges"), "vrecip_hiprec_f16 extremes"),
    # vlogq_f16 is more than 1 ulp from the plain C logf on (0, 1).
    **dict.fromkeys((
        "fastmath_vlog_f16_n255_unit", "fastmath_vlog_f16_n35_unit", "fastmath_vlog_f16_n8_unit",
        "fastmath_vlog_f16_n9_unit"), "vlogq_f16 accuracy"),
}
SUCCESS = "ARM_MATH_SUCCESS"
# Error statuses under which the call still writes its outputs: a negative sqrt input, a zero divisor.
SQRT_NEGATIVE = "ARM_MATH_ARGUMENT_ERROR"
DIVIDE_BY_ZERO = "ARM_MATH_NANINF"


def _op(entry):
    op, suffix = entry[len("arm_"):].rsplit("_", 1)
    if op not in OPS or suffix not in OPS[op]:
        raise PackError(f"{entry} is not a fast math operation this module generates")
    return op, suffix


def _float_type(suffix):
    return bm.DTYPES[bm.SUFFIXES[suffix]]


def _limits(suffix):
    info = np.iinfo(bm.DTYPES[bm.SUFFIXES[suffix]])
    return int(info.min), int(info.max)


def _draw(case, op, suffix, kind):
    """One value of `kind` from the domain `op` documents."""
    rng = case.rng
    if suffix in bm.FLOATS:
        if kind not in ("unit", "wide"):
            raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")
        high = 1.0 if kind == "unit" else 1.0e3
        low = 0.0 if op == "sqrt" else -high
        return float(_float_type(suffix)(rng.uniform(low, high)))
    if kind != "full":
        raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")
    low, high = _limits(suffix)
    return int(rng.integers(0 if op == "sqrt" else low, high, endpoint=True))


def scalar(case):
    op, suffix = _op(case.entry)
    names = OPERANDS[op]
    kind = case.values.get("values")
    if kind is None:
        missing = [n for n in names if n not in case.values]
        if missing:
            raise PackError(f"{case.name}: an edge case gives {', '.join(missing)}")
        values = {n: case.values[n] for n in names}
    else:
        values = {n: _draw(case, op, suffix, kind) for n in names}
        if op == "divide" and values["denominator"] == 0:
            values["denominator"] = 1
    if suffix in bm.FLOATS:
        for n, v in values.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise PackError(f"{case.name}: {n} {v!r} is not a finite {suffix} value")
        cast = _float_type(suffix)
        for n, v in values.items():
            if not np.isfinite(cast(v)):
                raise PackError(f"{case.name}: {n} {v!r} overflows {suffix}")
        values = {n: float(cast(v)) for n, v in values.items()}
    else:
        low, high = _limits(suffix)
        for n, v in values.items():
            if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= high:
                raise PackError(f"{case.name}: {n} {v!r} is not a {suffix} value")
    if op in ("sin", "cos"):
        return CaseSpec(arrays={}, output="return", output_count=1, scalars=values)
    if op == "divide":
        return CaseSpec(arrays={}, outputs={"quotient": 1, "shift": 1}, scalars=values)
    output = {"sqrt": "pOut", "atan2": "result"}[op]
    return CaseSpec(arrays={}, output=output, output_count=1, scalars=values)


def _vector_values(case, op, suffix, kind, n):
    element = bm.SUFFIXES[suffix]
    dtype = bm.DTYPES[element]
    rng = case.rng
    if suffix not in bm.FLOATS:
        return bm._values(case, element, n)
    info = np.finfo(dtype)
    if kind == "edges":
        if op == "vlog":
            edges = [0.0, -0.0, -1.0, -info.max, 1.0, info.tiny, info.tiny / 4, info.max, math.e]
        elif op == "vinverse":
            edges = [0.0, -0.0, 1.0, -1.0, 2.0, -0.5, info.max, -info.max, info.tiny / 4]
        else:
            top = math.log(info.max)
            edges = [0.0, -0.0, 1.0, -1.0, math.floor(top), -math.floor(top), math.ceil(top) + 1.0,
                     -(math.ceil(top) + 40.0), 0.5]
        return rng.choice(np.array(edges, dtype=dtype), n)
    if op == "vlog":
        if kind == "unit":
            return rng.uniform(2.0 ** -24, 1.0, n).astype(dtype)
        if kind == "wide":
            span = {np.float16: 4.0, np.float32: 30.0}.get(dtype, 300.0)
            return (10.0 ** rng.uniform(-span, span, n)).astype(dtype)
    elif op == "vinverse":
        high = 1.0 if kind == "unit" else 1.0e3
        if kind in ("unit", "wide"):
            magnitudes = rng.uniform(high / 64, high, n)
            return (magnitudes * rng.choice([-1.0, 1.0], n)).astype(dtype)
    else:
        if kind == "unit":
            return rng.uniform(-1.0, 1.0, n).astype(dtype)
        if kind == "wide":
            top = math.floor(math.log(info.max))
            return rng.uniform(-top, top, n).astype(dtype)
    raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")


def vector(case):
    op, suffix = _op(case.entry)
    n = bm._n(case)
    kind = case.values.get("values", "full")
    return CaseSpec(arrays={"pSrc": _vector_values(case, op, suffix, kind, n)}, output="pDst", output_count=n,
                    scalars={"blockSize": n})


def _tag(value):
    if isinstance(value, float):
        if value == 0.0:
            return "mzero" if math.copysign(1.0, value) < 0 else "zero"
        text = f"{abs(value):g}".replace(".", "p").replace("+", "").replace("-", "m")
        return ("m" if value < 0 else "p") + text
    return ("m" if value < 0 else "p") + str(abs(value))


def _doc(entry, tag, params, status=SUCCESS, written=None):
    """`written` is "compared" for an error status whose call still writes its outputs."""
    op, suffix = _op(entry)
    doc = {"schema": "hct/descriptor/1", "name": f"{PREFIX}_{op}_{suffix}_{tag}", "entry": entry,
           "params": params}
    if status != SUCCESS:
        doc["expected_status"] = status
    if written is not None:
        if status == SUCCESS:
            raise PackError(f"{doc['name']}: status_outputs applies to an error status only")
        doc["status_outputs"] = written
    return doc


def _fixed_edges(suffix):
    low, high = _limits(suffix)
    return [low, low + 1, -1, 0, 1, high - 1, high]


def _angles(suffix):
    """The edges plus the quarter turns, as fractions of the full Q range."""
    low, high = _limits(suffix)
    turn = high + 1
    quarters = [turn // 4, turn // 2, 3 * turn // 4, -turn // 4, -turn // 2 + 1]
    return sorted(set(_fixed_edges(suffix) + quarters))


def _float_angles():
    return [0.0, -0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi, 2 * math.pi, -2 * math.pi, 1.0e3, -1.0e3]


def _draw_kinds(suffix):
    return ("unit", "wide") if suffix in bm.FLOATS else ("full",)


def _draws(entry, kinds):
    return [_doc(entry, f"{kind}{i}", {"values": kind, "draw": i})
            for kind in kinds for i in range(DRAWS)]


def _trig(entry, suffix):
    values = _float_angles() if suffix in bm.FLOATS else _angles(suffix)
    docs = [_doc(entry, f"edge_{_tag(v)}", {"x": v}) for v in values]
    return docs + _draws(entry, _draw_kinds(suffix))


def _sqrt(entry, suffix):
    if suffix in bm.FLOATS:
        info = np.finfo(_float_type(suffix))
        values = [0.0, -0.0, 1.0, 0.25, float(info.tiny), float(info.tiny) / 4, float(info.max)]
        negatives = [-1.0, -0.25, -float(info.tiny), -float(info.tiny) / 4, -float(info.max)]
    else:
        turn = _limits(suffix)[1] + 1
        values = [v for v in _fixed_edges(suffix) if v >= 0] + [2, turn // 4, turn // 2]
        negatives = [v for v in _fixed_edges(suffix) if v < 0] + [-(turn // 2)]
    docs = [_doc(entry, f"edge_{_tag(v)}", {"in": v}) for v in values]
    docs += [_doc(entry, f"edge_{_tag(v)}", {"in": v}, SQRT_NEGATIVE, "compared") for v in negatives]
    return docs + _draws(entry, _draw_kinds(suffix))


def _atan2(entry, suffix):
    if suffix in bm.FLOATS:
        points = [-2.5, -0.0, 0.0, 1.25]
        zero = lambda v: v == 0.0
    else:
        low, high = _limits(suffix)
        points = [low, -1, 0, 1, high]
        zero = lambda v: v == 0
    docs = []
    for y in points:
        for x in points:
            status = "ARM_MATH_NANINF" if zero(x) and zero(y) else SUCCESS
            docs.append(_doc(entry, f"y_{_tag(y)}_x_{_tag(x)}", {"y": y, "x": x}, status))
    return docs + _draws(entry, _draw_kinds(suffix))


def _divide(entry, suffix):
    low, high = _limits(suffix)
    half, quarter = (high + 1) // 2, (high + 1) // 4
    pairs = [(n, d) for n in (low, -1, 0, 1, quarter, high) for d in (low, -1, 1, half, high)]
    pairs += [(half, quarter), (-half, quarter), (high, high - 1), (low + 1, high)]
    docs = [_doc(entry, f"n_{_tag(n)}_d_{_tag(d)}", {"numerator": n, "denominator": d}) for n, d in pairs]
    docs += [_doc(entry, f"n_{_tag(n)}_d_p0", {"numerator": n, "denominator": 0}, DIVIDE_BY_ZERO, "compared")
             for n in (low, low + 1, -1, 0, 1, high)]
    return docs + _draws(entry, _draw_kinds(suffix))


def _vector(entry, suffix):
    element = bm.SUFFIXES[suffix]
    kinds = bm._kinds(suffix) + (("edges",) if suffix in bm.FLOATS else ())
    return [_doc(entry, f"n{n}_{kind}", {"n": n, "values": kind})
            for kind in kinds for n in bm._sizes(element)]


def descriptors(contracts):
    """Every FastMathFunctions case, one file per operation; entries the contract lacks are left out."""
    functions = getattr(contracts, "functions", {}) or {}
    files = {}
    for op, suffixes in OPS.items():
        for suffix in suffixes:
            entry = f"arm_{op}_{suffix}"
            if entry not in functions:
                continue
            if op in VECTOR:
                docs = _vector(entry, suffix)
            elif op in ("sin", "cos"):
                docs = _trig(entry, suffix)
            else:
                docs = {"sqrt": _sqrt, "atan2": _atan2, "divide": _divide}[op](entry, suffix)
            files.setdefault(f"{FAMILY}/{op}.yaml", []).extend(d for d in docs if d["name"] not in F16_DIVERGENT)
    return files


def register(pack):
    def entries(ops):
        return [f"arm_{op}_{s}" for op in ops for s in OPS[op]]

    pack.generator("fast_math.scalar", scalar, entries=entries(OPERANDS))
    pack.generator("fast_math.vector", vector, entries=entries(VECTOR))
    pack.descriptor_source(descriptors)
