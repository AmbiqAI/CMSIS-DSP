"""Clarke and Park transforms for helia-core-tester.

Each case calls one stateless transform and compares both outputs against the host reference. Q31 cases
include full-scale products that exceed Q31 before the 64-bit sum is saturated, and neighbours of the
product-overflow and saturation boundaries. Park cases also exercise independent sine and cosine inputs; they
need not describe a unit rotation. Seeded draws cover the full fixed-point range and unit and wide floats.

The functions return no status and carry no state. Non-finite float inputs are not covered because hct
accepts finite scalar inputs only.
"""

import itertools
import math

HCT_PACK_API = "1.1"
OPS = {
    "clarke": (("Ia", "Ib"), ("pIalpha", "pIbeta")),
    "inv_clarke": (("Ialpha", "Ibeta"), ("pIa", "pIb")),
    "park": (("Ialpha", "Ibeta", "sinVal", "cosVal"), ("pId", "pIq")),
    "inv_park": (("Id", "Iq", "sinVal", "cosVal"), ("pIalpha", "pIbeta")),
}
MIN, MAX = -(1 << 31), (1 << 31) - 1
DRAWS = 8


def scalar(case):
    from helia_core_tester.pack import CaseSpec, PackError
    import numpy as np

    op, suffix = case.entry[4:].rsplit("_", 1)
    if op not in OPS or suffix not in ("f32", "q31"):
        raise PackError(f"{case.entry} is not a Clarke or Park transform")
    names, outputs = OPS[op]
    kind = case.values.get("values")
    if kind is None:
        values = {name: case.values.get(name) for name in names}
    elif suffix == "q31" and kind == "full":
        values = {name: int(case.rng.integers(MIN, MAX, endpoint=True)) for name in names}
    elif suffix == "f32" and kind in ("unit", "wide"):
        limit = 1.0 if kind == "unit" else 1.0e3
        values = {name: float(case.rng.uniform(-limit, limit)) for name in names}
        if op in ("park", "inv_park"):
            values.update({name: float(case.rng.uniform(-1.0, 1.0)) for name in ("sinVal", "cosVal")})
    else:
        raise PackError(f"{case.name}: invalid values {kind!r} for {suffix}")
    for name, value in values.items():
        if suffix == "q31":
            if isinstance(value, bool) or not isinstance(value, int) or not MIN <= value <= MAX:
                raise PackError(f"{case.name}: {name} {value!r} is not q31")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise PackError(f"{case.name}: {name} {value!r} is not finite f32")
            values[name] = float(np.float32(value))
            if not math.isfinite(values[name]):
                raise PackError(f"{case.name}: {name} {value!r} is outside f32")
    return CaseSpec(arrays={}, outputs={name: 1 for name in outputs}, scalars=values)


def _first(predicate, low, high):
    while low < high:
        mid = (low + high) // 2
        if predicate(mid):
            high = mid
        else:
            low = mid + 1
    return low


def _near(value):
    return [v for v in (value - 1, value, value + 1) if MIN <= v <= MAX]


def _q31_pairs(op):
    edges = [MIN, MIN + 1, -(1 << 30), -1, 0, 1, 1 << 30, MAX - 1, MAX]
    pairs = list(itertools.product(edges, repeat=2))
    if op == "clarke":
        a, b = 0x24F34E8B, 0x49E69D16
        wrap = _first(lambda x: (x * b >> 30) > MAX, 0, MAX)
        pairs += [(0, x) for x in _near(wrap) + _near(-wrap)]
        for fixed, sign in ((MAX, 1), (MIN, -1)):
            threshold = _first(lambda x: sign * ((fixed * a >> 30) + (sign * x * b >> 30)) >
                               (MAX if sign > 0 else -MIN), 0, wrap - 1)
            pairs += [(fixed, sign * x) for x in _near(threshold)]
    else:
        for fixed, sign in ((MAX, 1), (MIN, -1)):
            threshold = _first(lambda x: sign * ((fixed * 0x6ED9EBA1 >> 31) -
                                                  (-sign * x * 0x40000000 >> 31)) >
                               (MAX if sign > 0 else -MIN), 0, MAX)
            pairs += [(-sign * x, fixed) for x in _near(threshold)]
    return pairs


def _q31_quads(op):
    edges = [MIN, MIN + 1, -1, 0, 1, MAX - 1, MAX]
    angles = [(0, MAX), (MAX, 0), (0, MIN), (MIN, 0), (MAX, MAX), (MIN, MIN),
              (0x5A82799A, 0x5A82799A)]
    quads = [(a, b, s, c) for a, b in itertools.product(edges, repeat=2) for s, c in angles]
    # With positive full-scale sine and cosine, sweep the second coordinate through each
    # positive and negative saturation boundary for the addition and the subtraction.
    for a in (1 << 30, -(1 << 30)):
        for sign in (-1, 1):
            for add in (False, True):
                def exceeds(x):
                    b = sign * x
                    p = a * MAX >> 31
                    q = b * MAX >> 31
                    value = p + q if add else (q - p if op == "park" else p - q)
                    result_sign = -sign if op == "inv_park" and not add else sign
                    return result_sign * value > (MAX if result_sign > 0 else -MIN)
                if exceeds(MAX):
                    threshold = _first(exceeds, 0, MAX)
                    quads += [(a, sign * x, MAX, MAX) for x in _near(threshold)]
    return quads


def _float_cases(op):
    pairs = [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (1.0, -1.0), (-1.0, 1.0),
             (0.5, 0.25), (1.0e-30, -1.0e-30), (1.0e30, -1.0e30)]
    if op in ("park", "inv_park"):
        return [(a, b, s, c) for a, b in pairs for s, c in
                ((0.0, 1.0), (1.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (0.70710677, 0.70710677))]
    return pairs


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    docs = []
    for op, (names, _) in OPS.items():
        for suffix in ("f32", "q31"):
            entry = f"arm_{op}_{suffix}"
            if entry not in functions:
                continue
            cases = _float_cases(op) if suffix == "f32" else (
                _q31_quads(op) if op in ("park", "inv_park") else _q31_pairs(op))
            for index, values in enumerate(cases):
                docs.append({"schema": "hct/descriptor/1", "name": f"controller_{op}_{suffix}_edge{index}",
                             "entry": entry, "params": dict(zip(names, values))})
            for kind in (("unit", "wide") if suffix == "f32" else ("full",)):
                for index in range(DRAWS):
                    docs.append({"schema": "hct/descriptor/1", "name": f"controller_{op}_{suffix}_{kind}{index}",
                                 "entry": entry, "params": {"values": kind, "draw": index}})
    return {"ControllerFunctions/clarke_park.yaml": docs} if docs else {}


def register(pack):
    pack.generator("controller_clarke_park.scalar", scalar,
                   entries=[f"arm_{op}_{suffix}" for op in OPS for suffix in ("f32", "q31")])
    pack.descriptor_source(descriptors)
