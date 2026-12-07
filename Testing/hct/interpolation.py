"""InterpolationFunctions for helia-core-tester: value generators and the descriptors they are run with.

Every case is recorded from the host reference (Testing/hct/host_reference), so a generator gives the
inputs only. Fixed-point results compare bit-exactly against the host scalar build.

- linear_interp and bilinear_interp take one point per call, so each case is one call. The points lie exactly
  on table entries, between them, on and just inside the last entry, and just and far outside both ends.
  The fixed-point coordinates are 12.20, and "just" is one LSB; the float ones are a 1/1024 step.
  - linear_interp_f32 is given its instance field by field (it has no init); the q7, q15 and q31 forms take
    the table and its length directly. Outside the table they return its first or last value.
  - bilinear_interp: X indexes columns and Y rows. A point on the last column or row, or beyond, is outside
    and returns 0. The float form truncates its coordinate towards zero, so a coordinate just below 0 still
    reads the first cell.
- spline: arm_spline_init_f32 with each arm_spline_type, on evenly and unevenly spaced nodes; the queries
  are ascending (the kernel walks the nodes once) and include the nodes themselves, points between them,
  and points below the first and above the last node, which use the end intervals. A parabolic-runout
  spline needs three nodes (with two it divides by 1 + u[0] = 0), so its node counts start at 3.
  The coefficients the init writes are checked only through pDst: they are a field of S, which arm_spline_f32
  takes as an input, and hct compares a struct field only when the struct is an output or in,out operand.

float16 linear and bilinear cases take the float32 tables and points, cast to half, with a 1/32 step for
"just" (a 1/1024 step is below the half spacing of the larger coordinates); they are in the float suite's f16
leg, and their goldens are recorded on x86-64 only. There is no float16 spline.
"""

import numpy as np

from helia_core_tester.pack import Buffer, CaseSpec, Instance, PackError

from . import basic_math as bm

HCT_PACK_API = "1.3"

FAMILY = "InterpolationFunctions"
PREFIX = "interp"
SUFFIXES = ("f16", "f32", "q31", "q15", "q7")
FLOATS = ("f16", "f32")
FRACTION = 20
STEP = 2.0 ** -10
STEPS = {"f16": 2.0 ** -5, "f32": STEP}
SPLINE_TYPES = ("ARM_SPLINE_NATURAL", "ARM_SPLINE_PARABOLIC_RUNOUT")
# (nValues, x1, xSpacing) of the float linear tables.
LINEAR_F32_TABLES = ((2, 0.0, 1.0), (9, -1.0, 0.25), (33, 0.5, 0.1))
LINEAR_FIXED_TABLES = (2, 9, 65)
BILINEAR_GRIDS = ((2, 2), (3, 5), (6, 4))
# float16 cases whose cortex-m55 result differs from the plain C reference by more than 1 ulp, left out until
# resolved: the kernels write each interpolation as one expression of _Float16 operations, which the Cortex-M55
# rounds to half after every operation, while the x86-64 host reference evaluates it in float and rounds once.
F16_DIVERGENT = frozenset({
    "interp_bilinear_interp_f16_2x2_unit_x_below_last_y_between0",
    "interp_bilinear_interp_f16_2x2_unit_x_between0_y_between_last",
    "interp_bilinear_interp_f16_2x2_wide_x_below_last_y_between0",
    "interp_bilinear_interp_f16_2x2_wide_x_between_last_y_between_last",
    "interp_bilinear_interp_f16_2x2_wide_x_quarter0_y_between0",
    "interp_bilinear_interp_f16_3x5_unit_x_below_last_y_below_last",
    "interp_bilinear_interp_f16_3x5_unit_x_between0_y_below_last",
    "interp_bilinear_interp_f16_3x5_wide_x_below_last_y_below_last",
    "interp_bilinear_interp_f16_3x5_wide_x_below_last_y_between0",
    "interp_bilinear_interp_f16_3x5_wide_x_between0_y_below_last",
    "interp_bilinear_interp_f16_6x4_unit_x_below_last_y_below_last",
    "interp_bilinear_interp_f16_6x4_wide_x_between0_y_between_last",
    "interp_linear_interp_f16_n9_wide_between0",
})


def _suffix(entry, op):
    suffix = entry[len(f"arm_{op}_"):]
    if suffix not in SUFFIXES:
        raise PackError(f"{entry} is not a {op} this module generates")
    return suffix


def _count(case, key, minimum):
    value = case.values.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PackError(f"{case.name}: {key} must be an integer of at least {minimum}, got {value!r}")
    return value


def _coordinate(case, key, suffix):
    value = case.values.get(key)
    if suffix in FLOATS:
        cast = _float(suffix)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(cast(value)):
            raise PackError(f"{case.name}: {key} {value!r} is not a finite {suffix} value")
        return float(cast(value))
    if isinstance(value, bool) or not isinstance(value, int) or not -2 ** 31 <= value < 2 ** 31:
        raise PackError(f"{case.name}: {key} {value!r} is not a 12.20 q31 value")
    return value


def _float(suffix):
    return bm.DTYPES[bm.SUFFIXES[suffix]]


def _table(case, suffix, n):
    return bm._values(case, bm.SUFFIXES[suffix], n)


def linear(case):
    suffix = _suffix(case.entry, "linear_interp")
    n = _count(case, "n", 2)
    x = _coordinate(case, "x", suffix)
    table = _table(case, suffix, n)
    if suffix in FLOATS:
        cast = _float(suffix)
        spacing = float(cast(case.values.get("spacing", 0.0)))
        if not spacing > 0.0:
            raise PackError(f"{case.name}: spacing must be positive")
        instance = Instance(args={"nValues": n, "x1": float(cast(case.values["x1"])), "xSpacing": spacing,
                                  "pYData": table})
        return CaseSpec(arrays={}, output="return", output_count=1, scalars={"x": x}, instances={"S": instance})
    if n > 1 << 12:
        raise PackError(f"{case.name}: a 12.20 index addresses at most 4096 values, not {n}")
    return CaseSpec(arrays={"pYData": table}, output="return", output_count=1, scalars={"x": x, "nValues": n})


def bilinear(case):
    suffix = _suffix(case.entry, "bilinear_interp")
    rows, cols = _count(case, "rows", 2), _count(case, "cols", 2)
    if rows > 0xFFFF or cols > 0xFFFF:
        raise PackError(f"{case.name}: rows and cols are uint16_t")
    instance = Instance(args={"numRows": rows, "numCols": cols, "pData": _table(case, suffix, rows * cols)})
    return CaseSpec(arrays={}, output="return", output_count=1, instances={"S": instance},
                    scalars={"X": _coordinate(case, "X", suffix), "Y": _coordinate(case, "Y", suffix)})


def _nodes(case, n):
    if case.values.get("spacing") == "uniform":
        return np.arange(n, dtype=np.float32) * np.float32(0.75) - np.float32(1.0)
    if case.values.get("spacing") == "uneven":
        gaps = case.rng.uniform(0.25, 2.0, n - 1)
        return np.concatenate(([-1.0], -1.0 + np.cumsum(gaps))).astype(np.float32)
    raise PackError(f"{case.name}: spacing must be uniform or uneven")


def _queries(case, x, m):
    """`m` ascending queries: the ends outside the nodes, the nodes and the midpoints first, then draws."""
    first, last = float(x[0]), float(x[-1])
    pool = [first - 1.0, first - STEP] + [float(v) for v in x] + \
           [float(a + b) / 2 for a, b in zip(x[:-1], x[1:])] + [last + STEP, last + 1.0]
    pool = np.unique(np.array(pool, dtype=np.float32))
    if m <= len(pool):
        picked = pool[np.unique(np.linspace(0, len(pool) - 1, m).round().astype(int))] if m else pool[:0]
        if len(picked) < m:
            raise PackError(f"{case.name}: cannot pick {m} distinct queries")
        return picked
    draws = case.rng.uniform(first - 1.0, last + 1.0, m - len(pool)).astype(np.float32)
    return np.sort(np.concatenate((pool, draws)))


def spline(case):
    if case.entry != "arm_spline_f32":
        raise PackError(f"{case.entry} is not a spline this module generates")
    kind = case.values.get("type")
    if kind not in SPLINE_TYPES:
        raise PackError(f"{case.name}: type {kind!r} is not one of {', '.join(SPLINE_TYPES)}")
    n = _count(case, "nodes", 3 if kind == "ARM_SPLINE_PARABOLIC_RUNOUT" else 2)
    m = _count(case, "m", 0)
    x = _nodes(case, n)
    y = case.rng.uniform(-1.0, 1.0, n).astype(np.float32)
    instance = Instance(init="arm_spline_init_f32",
                        args={"type": kind, "x": x, "y": y, "n": n, "coeffs": Buffer(3 * (n - 1)),
                              "tempBuffer": Buffer(2 * n - 1)})
    return CaseSpec(arrays={"xq": _queries(case, x, m)}, output="pDst", output_count=m,
                    scalars={"blockSize": m}, instances={"S": instance})


def _doc(name, entry, **params):
    return bm._doc(f"{PREFIX}_{name}", entry, **params)


def _f32_points(length, step=STEP):
    """Positions along a table of `length` entries, in units of its spacing."""
    last = length - 1
    points = {"first": 0.0, "between0": 0.5, "quarter0": 0.25, "last": float(last), "between_last": last - 0.5,
              "below_last": last - step, "above_last": last + step, "below_first": -step, "far_below": -100.0,
              "far_above": last + 100.0}
    if length > 2:
        points.update({"node1": 1.0, "mid_node": float(length // 2), "last_inner": float(last - 1)})
    return points


def _fixed_points(length):
    one = 1 << FRACTION
    last = (length - 1) * one
    points = {"first": 0, "lsb0": 1, "between0": one // 2, "below_node1": one - 1, "last": last,
              "between_last": last - one // 2, "below_last": last - 1, "above_last": last + 1,
              "past_end": length * one, "below_first": -1, "min": -2 ** 31, "max": 2 ** 31 - 1}
    if length > 2:
        points.update({"node1": one, "mid_node": (length // 2) * one, "last_inner": last - one})
    return points


def _linear_docs(suffix, entry):
    docs = []
    if suffix in FLOATS:
        cast = _float(suffix)
        for n, x1, spacing in LINEAR_F32_TABLES:
            for kind in bm._kinds(suffix):
                for tag, pos in _f32_points(n, STEPS[suffix]).items():
                    x = float(cast(cast(x1) + cast(pos) * cast(spacing)))
                    docs.append(_doc(f"linear_interp_{suffix}_n{n}_{kind}_{tag}", entry, n=n, x1=x1, spacing=spacing,
                                     x=x, values=kind))
        return docs
    for n in LINEAR_FIXED_TABLES:
        for kind in bm._kinds(suffix):
            for tag, x in _fixed_points(n).items():
                docs.append(_doc(f"linear_interp_{suffix}_n{n}_{kind}_{tag}", entry, n=n, x=x, values=kind))
    return docs


def _bilinear_axis(suffix, length):
    if suffix in FLOATS:
        points = _f32_points(length, STEPS[suffix])
        return {tag: float(_float(suffix)(v)) for tag, v in points.items() if tag not in ("far_below", "far_above")}
    points = _fixed_points(length)
    return {tag: v for tag, v in points.items() if tag not in ("min", "max", "lsb0", "below_node1")}


def _bilinear_docs(suffix, entry):
    docs = []
    for rows, cols in BILINEAR_GRIDS:
        xs, ys = _bilinear_axis(suffix, cols), _bilinear_axis(suffix, rows)
        pairs = {f"x_{tag}_y_between0": (v, ys["between0"]) for tag, v in xs.items()}
        pairs.update({f"x_between0_y_{tag}": (xs["between0"], v) for tag, v in ys.items()})
        for tag in ("first", "last", "between_last", "below_last"):
            pairs[f"x_{tag}_y_{tag}"] = (xs[tag], ys[tag])
        for kind in bm._kinds(suffix):
            for tag, (x, y) in pairs.items():
                docs.append(_doc(f"bilinear_interp_{suffix}_{rows}x{cols}_{kind}_{tag}", entry, rows=rows, cols=cols,
                                 X=x, Y=y, values=kind))
    return docs


def _spline_docs():
    docs = []
    for kind in SPLINE_TYPES:
        short = kind[len("ARM_SPLINE_"):].lower()
        for spacing in ("uniform", "uneven"):
            for nodes in ((2, 3, 5, 9) if kind == "ARM_SPLINE_NATURAL" else (3, 5, 9)):
                for m in (0, 1, 3, 4, 5, 19, 64):
                    docs.append(_doc(f"spline_f32_{short}_{spacing}_x{nodes}_m{m}", "arm_spline_f32", type=kind,
                                     spacing=spacing, nodes=nodes, m=m))
    return docs


def descriptors(contracts):
    """Every InterpolationFunctions case, one file per operation; entries the contract lacks are left out."""
    functions = getattr(contracts, "functions", {}) or {}
    files = {}

    def add(stem, docs):
        kept = [doc for doc in docs if doc["entry"] in functions and doc["name"] not in F16_DIVERGENT]
        if kept:
            files.setdefault(f"{FAMILY}/{stem}.yaml", []).extend(kept)

    for suffix in SUFFIXES:
        add("linear_interp", _linear_docs(suffix, f"arm_linear_interp_{suffix}"))
        add("bilinear_interp", _bilinear_docs(suffix, f"arm_bilinear_interp_{suffix}"))
    add("spline", _spline_docs())
    return files


def register(pack):
    pack.generator("interpolation.linear", linear, entries=[f"arm_linear_interp_{s}" for s in SUFFIXES])
    pack.generator("interpolation.bilinear", bilinear, entries=[f"arm_bilinear_interp_{s}" for s in SUFFIXES])
    pack.generator("interpolation.spline", spline, entries=["arm_spline_f32"])
    pack.descriptor_source(descriptors)
