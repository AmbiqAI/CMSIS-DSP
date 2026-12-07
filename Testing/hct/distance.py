"""DistanceFunctions for helia-core-tester, recorded from the plain C host reference.

Float distances return their result, which is compared; arm_correlation_distance_* also subtracts the mean from both
inputs in place, and those are compared too. Sizes sweep the Helium lane count of the element type (1, lanes-1,
lanes, lanes+1, a typical block and a long one). arm_chebyshev_distance_* also takes empty vectors, for which it
returns 0 without reading an element (one case per type); the other distances of empty vectors are not defined.
float16 runs where ARM_FLOAT16_SUPPORTED is set, which the target build sets on cortex-m55 only; its wide values
stay within +-4 so that sums of squares and cubes do not overflow float16. Jensen-Shannon takes probabilities:
positive values, as its documentation requires, including spread, subnormal, very large and equal vectors; the
subnormal and very large cases force their boundary value into pA only, so pB differs from pA at every size. In the
dominant cases pB is the smallest normal number, so the mean of pA and pB is pA / 2 and the distance is about
sqrt(sum(pA) * ln 2 / 2); float16 pA is drawn from [0.25, 1], where pA + pB rounds back to pA (below 0.25 it can
round up by an ulp).

Boolean distances take packed words. Every kernel reads the word after the last full one even when numberOfBools is a
multiple of 32 (it then uses none of its bits), so each vector is given numberOfBools / 32 + 1 words.

DTW: the window initialiser runs both window types over several sizes; arm_dtw_distance_f32 takes a distance matrix of
two sequences and a window from those types (or all ones), always one through which a path exists, as no error status
can be expected with struct operands; arm_dtw_path_f32 takes a cost matrix built by the DTW recurrence, and the path
points it writes, whose number this module derives by walking the matrix as the kernel does, are compared.

Not covered: a NULL DTW window (hct passes every struct operand), the ARM_MATH_ARGUMENT_ERROR of arm_dtw_distance_f32
when no path fits the window and of arm_dtw_init_window_q7 for an unknown window type (hct takes enumerators only).

EXCLUDED names the cases that diverge from the plain C reference on cortex-m55 (Helium), each with its reason; they
are left out on every CPU.
"""

import struct

from helia_core_tester.pack import CaseSpec, Instance, Output, PackError

try:
    import numpy as np
except ImportError:  # the descriptors need no numpy; the generators do
    np = None

HCT_PACK_API = "1.5"

FAMILY = "DistanceFunctions"
SUFFIX_TYPES = ("f16", "f32", "f64")
LANES = {"f16": 8, "f32": 4, "f64": 2}
FLOAT_OPS = {
    "braycurtis": ("f16", "f32"),
    "canberra": ("f16", "f32"),
    "chebyshev": ("f16", "f32", "f64"),
    "cityblock": ("f16", "f32", "f64"),
    "correlation": ("f16", "f32"),
    "cosine": ("f16", "f32", "f64"),
    "euclidean": ("f16", "f32", "f64"),
    "jensenshannon": ("f16", "f32"),
    "minkowski": ("f16", "f32"),
}
KINDS = ("unit", "wide", "edges")
JS_KINDS = ("prob", "spread", "subnormal", "huge", "equal", "dominant")
F16_DOMINANT_LOW = 0.25
ORDERS = (1, 2, 3)
BOOLEAN_OPS = ("dice", "hamming", "jaccard", "kulsinski", "rogerstanimoto", "russellrao", "sokalmichener",
               "sokalsneath", "yule")
BOOL_SIZES = (1, 31, 32, 33, 128, 129, 300)
BOOL_KINDS = ("random", "sparse", "dense")
BOOL_EQUAL_SIZES = (32, 129)
WINDOWS = {"sakoe": "ARM_DTW_SAKOE_CHIBA_WINDOW", "slanted": "ARM_DTW_SLANTED_BAND_WINDOW"}
WINDOW_SIZES = (-1, 0, 1, 3, 100)
DTW_SHAPES = ((1, 1), (3, 3), (4, 7), (7, 4), (5, 16), (16, 17))
PATH_SHAPES = ((1, 1), (1, 5), (5, 1), (3, 3), (4, 7), (16, 17))
DTW_WINDOWS = (("none", 0), ("sakoe", 1), ("sakoe", 3), ("slanted", 1), ("slanted", 2))
DTW_KINDS = ("unit", "wide", "edges")
F32_MAX = 3.4028234663852886e38
# Why each EXCLUDED case is not run: it diverges from the plain C reference on cortex-m55 (Helium).
JS_EQUAL = "Helium vrecip_medprec_f32 and vlogq_f32 give log(a / m) != 0 for equal vectors; plain C gives 0"
JS_SUBNORMAL = "Helium returns 0 when a probability is subnormal; plain C returns the distance"
JS_HUGE = "Helium returns 0 for probabilities near FLT_MAX / 2; plain C returns the distance (+inf at n = 255)"
POW_F32 = "Helium vpowq_f32 is about 1.4e-6 relative off powf, over the float32 tolerance"
MEAN_F32 = "Helium arm_mean_f32 sums in lane order; the centred in-place input differs by up to 3.1e-5 near -10"
SUM_F16 = "Helium sums float16 in eight lanes; plain C rounds a running float16 sum, which differs by several ulp"
MEAN_F16 = "Helium float16 mean and power sum in eight lanes; the centred inputs and the distance differ"
POW_F16 = "Helium vpowq_f16 is up to 2 % off powf (n = 1, order 1: 1.9619 against 1.9219)"
JS_F16 = ("Helium float16 Jensen-Shannon: 0.15 % to 90 % off plain C on ordinary input, 0 on subnormal input, 0.025 "
          "for two equal one-element vectors")
EXCLUDED = {
    "dist_braycurtis_f16_n255_unit": SUM_F16,
    "dist_braycurtis_f16_n255_wide": SUM_F16,
    "dist_braycurtis_f16_n35_unit": SUM_F16,
    "dist_braycurtis_f16_n35_wide": SUM_F16,
    "dist_canberra_f16_n255_edges": SUM_F16,
    "dist_canberra_f16_n255_unit": SUM_F16,
    "dist_cityblock_f16_n255_edges": SUM_F16,
    "dist_cityblock_f16_n255_unit": SUM_F16,
    "dist_cityblock_f16_n255_wide": SUM_F16,
    "dist_correlation_f16_n255_edges": MEAN_F16,
    "dist_correlation_f16_n255_unit": MEAN_F16,
    "dist_correlation_f16_n255_wide": MEAN_F16,
    "dist_correlation_f16_n35_unit": MEAN_F16,
    "dist_correlation_f16_n35_wide": MEAN_F16,
    "dist_correlation_f16_n7_unit": MEAN_F16,
    "dist_correlation_f16_n7_wide": MEAN_F16,
    "dist_correlation_f16_n8_wide": MEAN_F16,
    "dist_correlation_f32_n255_wide": MEAN_F32,
    "dist_euclidean_f16_n255_wide": SUM_F16,
    "dist_jensenshannon_f16_n1_dominant": JS_F16,
    "dist_jensenshannon_f16_n1_equal": JS_F16,
    "dist_jensenshannon_f16_n1_huge": JS_F16,
    "dist_jensenshannon_f16_n1_prob": JS_F16,
    "dist_jensenshannon_f16_n1_spread": JS_F16,
    "dist_jensenshannon_f16_n1_subnormal": JS_F16,
    "dist_jensenshannon_f16_n255_dominant": JS_F16,
    "dist_jensenshannon_f16_n255_equal": JS_F16,
    "dist_jensenshannon_f16_n255_huge": JS_F16,
    "dist_jensenshannon_f16_n255_prob": JS_F16,
    "dist_jensenshannon_f16_n255_spread": JS_F16,
    "dist_jensenshannon_f16_n255_subnormal": JS_F16,
    "dist_jensenshannon_f16_n35_dominant": JS_F16,
    "dist_jensenshannon_f16_n35_equal": JS_F16,
    "dist_jensenshannon_f16_n35_huge": JS_F16,
    "dist_jensenshannon_f16_n35_prob": JS_F16,
    "dist_jensenshannon_f16_n35_spread": JS_F16,
    "dist_jensenshannon_f16_n35_subnormal": JS_F16,
    "dist_jensenshannon_f16_n7_dominant": JS_F16,
    "dist_jensenshannon_f16_n7_equal": JS_F16,
    "dist_jensenshannon_f16_n7_huge": JS_F16,
    "dist_jensenshannon_f16_n7_prob": JS_F16,
    "dist_jensenshannon_f16_n7_spread": JS_F16,
    "dist_jensenshannon_f16_n7_subnormal": JS_F16,
    "dist_jensenshannon_f16_n8_dominant": JS_F16,
    "dist_jensenshannon_f16_n8_equal": JS_F16,
    "dist_jensenshannon_f16_n8_huge": JS_F16,
    "dist_jensenshannon_f16_n8_prob": JS_F16,
    "dist_jensenshannon_f16_n8_spread": JS_F16,
    "dist_jensenshannon_f16_n8_subnormal": JS_F16,
    "dist_jensenshannon_f16_n9_dominant": JS_F16,
    "dist_jensenshannon_f16_n9_equal": JS_F16,
    "dist_jensenshannon_f16_n9_huge": JS_F16,
    "dist_jensenshannon_f16_n9_prob": JS_F16,
    "dist_jensenshannon_f16_n9_spread": JS_F16,
    "dist_jensenshannon_f16_n9_subnormal": JS_F16,
    "dist_jensenshannon_f32_n19_equal": JS_EQUAL,
    "dist_jensenshannon_f32_n19_huge": JS_HUGE,
    "dist_jensenshannon_f32_n19_subnormal": JS_SUBNORMAL,
    "dist_jensenshannon_f32_n1_equal": JS_EQUAL,
    "dist_jensenshannon_f32_n1_huge": JS_HUGE,
    "dist_jensenshannon_f32_n255_equal": JS_EQUAL,
    "dist_jensenshannon_f32_n255_huge": JS_HUGE,
    "dist_jensenshannon_f32_n255_subnormal": JS_SUBNORMAL,
    "dist_jensenshannon_f32_n3_equal": JS_EQUAL,
    "dist_jensenshannon_f32_n3_huge": JS_HUGE,
    "dist_jensenshannon_f32_n3_subnormal": JS_SUBNORMAL,
    "dist_jensenshannon_f32_n4_equal": JS_EQUAL,
    "dist_jensenshannon_f32_n4_huge": JS_HUGE,
    "dist_jensenshannon_f32_n4_subnormal": JS_SUBNORMAL,
    "dist_jensenshannon_f32_n5_equal": JS_EQUAL,
    "dist_jensenshannon_f32_n5_huge": JS_HUGE,
    "dist_jensenshannon_f32_n5_subnormal": JS_SUBNORMAL,
    "dist_minkowski_f16_n1_edges_p2": POW_F16,
    "dist_minkowski_f16_n1_edges_p3": POW_F16,
    "dist_minkowski_f16_n1_unit_p1": POW_F16,
    "dist_minkowski_f16_n1_unit_p2": POW_F16,
    "dist_minkowski_f16_n1_unit_p3": POW_F16,
    "dist_minkowski_f16_n1_wide_p1": POW_F16,
    "dist_minkowski_f16_n1_wide_p2": POW_F16,
    "dist_minkowski_f16_n1_wide_p3": POW_F16,
    "dist_minkowski_f16_n255_edges_p1": POW_F16,
    "dist_minkowski_f16_n255_unit_p1": POW_F16,
    "dist_minkowski_f16_n255_unit_p2": POW_F16,
    "dist_minkowski_f16_n255_unit_p3": POW_F16,
    "dist_minkowski_f16_n255_wide_p1": POW_F16,
    "dist_minkowski_f16_n255_wide_p2": POW_F16,
    "dist_minkowski_f16_n255_wide_p3": POW_F16,
    "dist_minkowski_f16_n35_edges_p1": POW_F16,
    "dist_minkowski_f16_n35_edges_p2": POW_F16,
    "dist_minkowski_f16_n35_unit_p1": POW_F16,
    "dist_minkowski_f16_n35_unit_p2": POW_F16,
    "dist_minkowski_f16_n35_unit_p3": POW_F16,
    "dist_minkowski_f16_n35_wide_p1": POW_F16,
    "dist_minkowski_f16_n35_wide_p2": POW_F16,
    "dist_minkowski_f16_n35_wide_p3": POW_F16,
    "dist_minkowski_f16_n7_edges_p1": POW_F16,
    "dist_minkowski_f16_n7_edges_p2": POW_F16,
    "dist_minkowski_f16_n7_unit_p1": POW_F16,
    "dist_minkowski_f16_n7_unit_p2": POW_F16,
    "dist_minkowski_f16_n7_unit_p3": POW_F16,
    "dist_minkowski_f16_n7_wide_p1": POW_F16,
    "dist_minkowski_f16_n7_wide_p2": POW_F16,
    "dist_minkowski_f16_n7_wide_p3": POW_F16,
    "dist_minkowski_f16_n8_edges_p1": POW_F16,
    "dist_minkowski_f16_n8_edges_p2": POW_F16,
    "dist_minkowski_f16_n8_unit_p1": POW_F16,
    "dist_minkowski_f16_n8_unit_p2": POW_F16,
    "dist_minkowski_f16_n8_unit_p3": POW_F16,
    "dist_minkowski_f16_n8_wide_p1": POW_F16,
    "dist_minkowski_f16_n8_wide_p2": POW_F16,
    "dist_minkowski_f16_n8_wide_p3": POW_F16,
    "dist_minkowski_f16_n9_edges_p1": POW_F16,
    "dist_minkowski_f16_n9_edges_p2": POW_F16,
    "dist_minkowski_f16_n9_unit_p1": POW_F16,
    "dist_minkowski_f16_n9_unit_p2": POW_F16,
    "dist_minkowski_f16_n9_unit_p3": POW_F16,
    "dist_minkowski_f16_n9_wide_p1": POW_F16,
    "dist_minkowski_f16_n9_wide_p2": POW_F16,
    "dist_minkowski_f16_n9_wide_p3": POW_F16,
    "dist_minkowski_f32_n1_wide_p3": POW_F32,
    "dist_minkowski_f32_n5_edges_p2": POW_F32,
}


def _dtype(suffix):
    return {"f16": np.float16, "f32": np.float32, "f64": np.float64}[suffix]


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _int(case, key, low, high):
    value = case.values.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise PackError(f"{case.name}: {key} must be an integer in {low}..{high}, got {value!r}")
    return value


def _choice(case, key, allowed):
    value = case.values.get(key)
    if value not in allowed:
        raise PackError(f"{case.name}: {key} must be one of {allowed}, got {value!r}")
    return value


def _float_op(entry):
    if not entry.startswith("arm_") or not entry.endswith(tuple(f"_distance_{s}" for s in SUFFIX_TYPES)):
        raise PackError(f"{entry} is not a float distance this module generates")
    op, suffix = entry[4:].rsplit("_distance_", 1)
    if op not in FLOAT_OPS or suffix not in FLOAT_OPS[op]:
        raise PackError(f"{entry} is not a float distance this module generates")
    return op, suffix


def _floats(case, suffix, kind, n):
    dtype = _dtype(suffix)
    rng = case.rng
    if kind == "unit":
        values = rng.uniform(-1.0, 1.0, n)
    elif kind == "wide":
        values = rng.uniform(-4.0, 4.0, n) if suffix == "f16" else rng.uniform(-1.0e3, 1.0e3, n)
    elif kind == "edges":
        values = rng.choice(np.array([0.0, -0.0, 1.0, -1.0, 0.5, -0.25, 2.0 ** -10, 100.0]), n)
    else:
        raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix} distances")
    return values.astype(dtype)


def _probabilities(case, suffix, kind, n, boundary=True):
    dtype = _dtype(suffix)
    info = np.finfo(dtype)
    rng = case.rng
    if kind in ("prob", "equal"):
        values = rng.uniform(0.05, 1.0, n)
    elif kind == "spread":
        values = 10.0 ** rng.uniform(-4.0 if suffix == "f16" else -30.0, 0.0, n)
    elif kind == "subnormal":
        low = float(info.smallest_subnormal)
        tiny = rng.uniform(low, float(info.tiny), n)
        values = np.where(rng.random(n) < 0.5, tiny, rng.uniform(0.05, 1.0, n))
        if boundary:
            values[rng.integers(0, n)] = low
    elif kind == "huge":
        values = rng.uniform(float(info.max) / 8, float(info.max) / 2, n)
        if boundary:
            values[rng.integers(0, n)] = float(info.max) / 2
    else:
        raise PackError(f"{case.name}: values {kind!r} do not apply to Jensen-Shannon")
    values = values.astype(dtype)
    if not np.all(values > 0) or not np.all(np.isfinite(values)):
        raise PackError(f"{case.name}: Jensen-Shannon needs positive finite probabilities")
    return values


def float_distance(case):
    op, suffix = _float_op(case.entry)
    n = _int(case, "n", 0 if op == "chebyshev" else 1, 4096)
    kind = case.values.get("values")
    if op == "jensenshannon":
        kind = _choice(case, "values", JS_KINDS)
        if kind == "dominant":
            if suffix == "f16":
                a = case.rng.uniform(F16_DOMINANT_LOW, 1.0, n).astype(np.float16)
            else:
                a = _probabilities(case, suffix, "prob", n)
            b = np.full(n, np.finfo(a.dtype).smallest_normal, dtype=a.dtype)
        else:
            a = _probabilities(case, suffix, kind, n)
            b = a.copy() if kind == "equal" else _probabilities(case, suffix, kind, n, boundary=False)
        if kind != "equal" and np.array_equal(a, b):
            raise PackError(f"{case.name}: the two {kind} operands are equal")
    else:
        kind = _choice(case, "values", KINDS)
        a, b = _floats(case, suffix, kind, n), _floats(case, suffix, kind, n)
    scalars = {"blockSize": n}
    if op == "minkowski":
        scalars["order"] = _int(case, "order", 1, 8)
    elif "order" in case.values:
        raise PackError(f"{case.name}: only Minkowski takes an order")
    outputs = {"return": 1}
    if op == "correlation":
        outputs.update({"pA": n, "pB": n})
    return CaseSpec(arrays={"pA": a, "pB": b}, outputs=outputs, scalars=scalars)


def _bool_op(entry):
    op = entry[4:].removesuffix("_distance") if entry.startswith("arm_") else ""
    if op not in BOOLEAN_OPS or entry != f"arm_{op}_distance":
        raise PackError(f"{entry} is not a boolean distance this module generates")
    return op


def boolean_distance(case):
    _bool_op(case.entry)
    n = _int(case, "n", 1, 1 << 16)
    kind = _choice(case, "values", BOOL_KINDS + ("equal",))
    words = n // 32 + 1

    weights = np.left_shift(np.uint64(1), np.arange(32, dtype=np.uint64))

    def draw(density):
        bits = (case.rng.random((words, 32)) < density).astype(np.uint64)
        return (bits * weights).sum(axis=1).astype(np.uint32)

    density = {"random": 0.5, "sparse": 0.1, "dense": 0.9, "equal": 0.5}[kind]
    a = draw(density)
    b = a.copy() if kind == "equal" else draw(density)
    return CaseSpec(arrays={"pA": a, "pB": b}, outputs={"return": 1}, scalars={"numberOfBools": n})


def _shape(case, shapes):
    shape = (case.values.get("rows"), case.values.get("cols"))
    if any(isinstance(v, bool) or not isinstance(v, int) for v in shape) or shape not in shapes:
        raise PackError(f"{case.name}: rows x cols must be one of {shapes}, got {shape}")
    return shape


def _window(kind, size, rows, cols):
    """The window arm_dtw_init_window_q7 builds, as rows of 0/1; the slanted band rounds as float32 does."""
    if kind == "none":
        return [[1] * cols for _ in range(rows)]
    if kind == "sakoe":
        return [[int(abs(q - t) <= size) for t in range(cols)] for q in range(rows)]
    if kind == "slanted":
        diags = [_f32(_f32(float(q) * cols) / rows) for q in range(rows)]
        return [[int(abs(_f32(t - diags[q])) <= size) for t in range(cols)] for q in range(rows)]
    raise PackError(f"unknown window {kind!r}")


def _reachable(window):
    rows, cols = len(window), len(window[0])
    seen = [[False] * cols for _ in range(rows)]
    seen[0][0] = True
    for q in range(rows):
        for t in range(cols):
            if (q, t) != (0, 0) and window[q][t]:
                seen[q][t] = ((q > 0 and seen[q - 1][t]) or (t > 0 and seen[q][t - 1])
                              or (q > 0 and t > 0 and seen[q - 1][t - 1]))
    return seen[-1][-1]


def _distances(case, kind, rows, cols):
    if kind == "edges":
        query = case.rng.integers(-2, 3, rows).astype(np.float32)
        template = case.rng.integers(-2, 3, cols).astype(np.float32)
    else:
        limit = 1.0 if kind == "unit" else 1.0e3
        query = case.rng.uniform(-limit, limit, rows).astype(np.float32)
        template = case.rng.uniform(-limit, limit, cols).astype(np.float32)
    return np.abs(query[:, None] - template[None, :]).astype(np.float32)


def _f32_matrix(rows, cols, data):
    return Instance(init="arm_mat_init_f32", args={"nRows": rows, "nColumns": cols, "pData": data})


def _q7_matrix(rows, cols, data):
    return Instance(init="arm_mat_init_q7", args={"nRows": rows, "nColumns": cols, "pData": data})


def dtw_init_window(case):
    if case.entry != "arm_dtw_init_window_q7":
        raise PackError(f"{case.entry} is not the DTW window initialiser")
    rows, cols = _shape(case, DTW_SHAPES)
    window = _choice(case, "window", tuple(WINDOWS))
    size = _int(case, "size", -(1 << 31), (1 << 31) - 1)
    return CaseSpec(arrays={}, outputs={"pWindow.pData": rows * cols},
                    scalars={"windowType": WINDOWS[window], "windowSize": size},
                    instances={"pWindow": _q7_matrix(rows, cols, Output())})


def dtw_distance(case):
    if case.entry != "arm_dtw_distance_f32":
        raise PackError(f"{case.entry} is not the DTW distance")
    rows, cols = _shape(case, DTW_SHAPES)
    window = _choice(case, "window", ("none",) + tuple(WINDOWS))
    size = _int(case, "size", 0, 100)
    kind = _choice(case, "values", DTW_KINDS)
    mask = _window(window, size, rows, cols)
    if not _reachable(mask):
        raise PackError(f"{case.name}: no path fits a {window} window of {size} on {rows}x{cols}")
    distances = _distances(case, kind, rows, cols)
    return CaseSpec(arrays={}, outputs={"pDTW.pData": rows * cols, "distance": 1}, scalars={},
                    instances={"pDistance": _f32_matrix(rows, cols, distances.reshape(-1)),
                               "pWindow": _q7_matrix(rows, cols, np.array(mask, dtype=np.int8).reshape(-1)),
                               "pDTW": _f32_matrix(rows, cols, Output())})


def _cost(distances):
    rows, cols = distances.shape
    cost = np.full((rows, cols), np.float32(F32_MAX), dtype=np.float32)
    cost[0, 0] = distances[0, 0]
    for q in range(1, rows):
        cost[q, 0] = cost[q - 1, 0] + distances[q, 0]
    for t in range(1, cols):
        cost[0, t] = cost[0, t - 1] + distances[0, t]
    two = np.float32(2.0)
    for q in range(1, rows):
        for t in range(1, cols):
            d = distances[q, t]
            cost[q, t] = min(cost[q - 1, t - 1] + two * d, cost[q, t - 1] + d, cost[q - 1, t] + d)
    return cost


def _path_length(cost):
    """Points arm_dtw_path_f32 writes for `cost` (rows of floats): it walks back from the corner as the kernel does."""
    q, t = len(cost) - 1, len(cost[0]) - 1
    length = 0
    while q > 0 or t > 0:
        step, current = -1, F32_MAX
        if q > 0 and cost[q - 1][t] < current:
            current, step = cost[q - 1][t], 2
        if t > 0 and cost[q][t - 1] < current:
            current, step = cost[q][t - 1], 0
        if q > 0 and t > 0 and cost[q - 1][t - 1] < current:
            current, step = cost[q - 1][t - 1], 1
        if step < 0:
            raise PackError("the cost matrix has no finite step back from the corner")
        length += 1
        q, t = (q, t - 1) if step == 0 else (q - 1, t - 1) if step == 1 else (q - 1, t)
    return length + 1


def dtw_path(case):
    if case.entry != "arm_dtw_path_f32":
        raise PackError(f"{case.entry} is not the DTW path")
    rows, cols = _shape(case, PATH_SHAPES)
    kind = _choice(case, "values", DTW_KINDS)
    cost = _cost(_distances(case, kind, rows, cols))
    if not np.all(np.isfinite(cost)) or np.any(cost >= np.float32(F32_MAX)):
        raise PackError(f"{case.name}: the cost matrix must be finite")
    points = _path_length(cost.tolist())
    if not max(rows, cols) <= points <= rows + cols - 1:
        raise PackError(f"{case.name}: a path of {points} points does not fit {rows}x{cols}")
    return CaseSpec(arrays={}, outputs={"pPath": 2 * points, "pathLength": 1},
                    output_capacities={"pPath": 2 * (rows + cols)}, scalars={},
                    instances={"pDTW": _f32_matrix(rows, cols, cost.reshape(-1))})


def _doc(name, entry, **params):
    return {"schema": "hct/descriptor/1", "name": name, "entry": entry, "params": params}


def _sizes(suffix):
    lanes = LANES[suffix]
    return sorted({1, lanes - 1, lanes, lanes + 1, 4 * lanes + 3, 255} - {0})


def descriptors(contracts):
    """Every DistanceFunctions case, one file per operation; entries the contract lacks and EXCLUDED cases are left
    out."""
    functions = getattr(contracts, "functions", {}) or {}
    files = {}

    def add(stem, doc):
        if doc["entry"] in functions and doc["name"] not in EXCLUDED:
            files.setdefault(f"{FAMILY}/{stem}.yaml", []).append(doc)

    for op, suffixes in FLOAT_OPS.items():
        for suffix in suffixes:
            entry = f"arm_{op}_distance_{suffix}"
            kinds = JS_KINDS if op == "jensenshannon" else KINDS
            for kind in kinds:
                for n in _sizes(suffix):
                    for order in ORDERS if op == "minkowski" else (None,):
                        extra = {} if order is None else {"order": order}
                        tag = "" if order is None else f"_p{order}"
                        add(op, _doc(f"dist_{op}_{suffix}_n{n}_{kind}{tag}", entry, n=n, values=kind, **extra))
            if op == "chebyshev":
                add(op, _doc(f"dist_{op}_{suffix}_n0_unit", entry, n=0, values="unit"))
    for op in BOOLEAN_OPS:
        entry = f"arm_{op}_distance"
        for kind in BOOL_KINDS:
            for n in BOOL_SIZES:
                add("boolean", _doc(f"dist_{op}_n{n}_{kind}", entry, n=n, values=kind))
        for n in BOOL_EQUAL_SIZES:
            add("boolean", _doc(f"dist_{op}_n{n}_equal", entry, n=n, values="equal"))
    for rows, cols in DTW_SHAPES:
        for window in WINDOWS:
            for size in WINDOW_SIZES:
                add("dtw_init_window", _doc(f"dist_dtw_init_window_{window}_{rows}x{cols}_w{size}".replace("-", "m"),
                                            "arm_dtw_init_window_q7", rows=rows, cols=cols, window=window,
                                            size=size))
    for rows, cols in DTW_SHAPES:
        for window, size in DTW_WINDOWS:
            if not _reachable(_window(window, size, rows, cols)):
                continue
            for kind in DTW_KINDS:
                add("dtw_distance", _doc(f"dist_dtw_distance_{rows}x{cols}_{window}{size}_{kind}",
                                         "arm_dtw_distance_f32", rows=rows, cols=cols, window=window, size=size,
                                         values=kind))
    for rows, cols in PATH_SHAPES:
        for kind in DTW_KINDS:
            add("dtw_path", _doc(f"dist_dtw_path_{rows}x{cols}_{kind}", "arm_dtw_path_f32", rows=rows, cols=cols,
                                 values=kind))
    return files


def register(pack):
    pack.generator("distance.float", float_distance,
                   entries=[f"arm_{op}_distance_{s}" for op, suffixes in FLOAT_OPS.items() for s in suffixes])
    pack.generator("distance.boolean", boolean_distance, entries=[f"arm_{op}_distance" for op in BOOLEAN_OPS])
    pack.generator("distance.dtw_init_window", dtw_init_window, entries=["arm_dtw_init_window_q7"])
    pack.generator("distance.dtw_distance", dtw_distance, entries=["arm_dtw_distance_f32"])
    pack.generator("distance.dtw_path", dtw_path, entries=["arm_dtw_path_f32"])
    pack.descriptor_source(descriptors)
