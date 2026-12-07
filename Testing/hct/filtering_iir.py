"""IIR filters for helia-core-tester: biquad cascades, IIR lattices and Levinson-Durbin, recorded from the plain C
host reference.

A processing case is one call of a streamed filter. "init" cases start from the state the public init function
clears, as the first block of a stream does: the init is given a state buffer filled with non-zero sentinels
(SENTINELS), so a missing or incomplete clear changes the output. "resume" cases start from a non-zero state set
field by field, as a later block does. Both compare the output. The state a call leaves for the next block is not
compared: the processing functions take a const instance, and a pack case compares fields of writable instances
only. The init functions are also called as entries, which compare the biquads' scalar fields and check that the
state writes stay within the buffer. The pack cannot seed an entry's out pointer (only in and in,out pointers take
contents), so the state these cases compare starts zeroed and their clearing is checked by the "init" processing
cases above; arm_iir_lattice_init_* document their instance as [in], so its fields are compared only through those
processing cases too.

Coefficients are stable sections (poles inside radius 0.95). Inputs follow each kernel's documented scaling: the
Q31 biquads and arm_biquad_cascade_df1_fast_q15 take inputs in [-0.25, 0.25), arm_iir_lattice_q31 inputs scaled
down by 2*log2(numStages) bits. Fixed-point outputs compare bit-exactly. The 0 coefficient slot of the q15 biquad
stays 0, as documented. The Levinson-Durbin autocorrelations are those of filtered noise, whose prediction
coefficients stay below 0.9 in magnitude so that they fit in Q31.

arm_biquad_cascade_df1_f32 on cortex-m55 runs its Helium path, which reads the coefficients
arm_biquad_cascade_df1_mve_init_f32 derives; there the case sets the instance field by field with those coefficients,
computed as that init does, and from a zeroed state for "init" cases. Its goldens come from
host_reference/helium_order/arm_biquad_cascade_df1_f32.c, the Helium algorithm in plain C.

Not covered:
- arm_biquad_cascade_df1_mve_init_f32 and _f16: pCoeffsMod is an array of arm_biquad_mod_coef_f32 (a struct with a
  2-D field), which a pack case cannot allocate, and the host reference does not build the MVE init.
- float16: the profile builds cortex-m55-dsp with DISABLEFLOAT16 while hct gives that CPU fp16_execution, so an f16
  case would fail to build there; a pack descriptor cannot be skipped on one CPU.
"""

import math

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, PackError

from . import basic_math as bm

HCT_PACK_API = "1.5"

FAMILY = "FilteringFunctions"
DTYPES = {"f32": np.float32, "f64": np.float64, "q15": np.int16, "q31": np.int32}
FLOATS = ("f32", "f64")
# entry -> (struct, init, suffix, coefficients per stage, state words per stage, channels)
BIQUADS = {
    "arm_biquad_cascade_df1_f32": ("df1", "arm_biquad_cascade_df1_init_f32", "f32", 5, 4, 1),
    "arm_biquad_cascade_df1_q15": ("df1", "arm_biquad_cascade_df1_init_q15", "q15", 6, 4, 1),
    "arm_biquad_cascade_df1_fast_q15": ("df1", "arm_biquad_cascade_df1_init_q15", "q15", 6, 4, 1),
    "arm_biquad_cascade_df1_q31": ("df1", "arm_biquad_cascade_df1_init_q31", "q31", 5, 4, 1),
    "arm_biquad_cascade_df1_fast_q31": ("df1", "arm_biquad_cascade_df1_init_q31", "q31", 5, 4, 1),
    "arm_biquad_cas_df1_32x64_q31": ("df1_32x64", "arm_biquad_cas_df1_32x64_init_q31", "q31", 5, 4, 1),
    "arm_biquad_cascade_df2T_f32": ("df2T", "arm_biquad_cascade_df2T_init_f32", "f32", 5, 2, 1),
    "arm_biquad_cascade_df2T_f64": ("df2T", "arm_biquad_cascade_df2T_init_f64", "f64", 5, 2, 1),
    "arm_biquad_cascade_stereo_df2T_f32": ("stereo_df2T", "arm_biquad_cascade_stereo_df2T_init_f32", "f32", 5, 4, 2),
}
BIQUAD_INITS = {init: (suffix, ncoef, nstate) for _, init, suffix, ncoef, nstate, _ in BIQUADS.values()}
# Entries whose inputs the documentation asks to lie in [-0.25, 0.25).
QUARTER_RANGE = {"arm_biquad_cascade_df1_fast_q15", "arm_biquad_cascade_df1_q31", "arm_biquad_cascade_df1_fast_q31",
                 "arm_biquad_cas_df1_32x64_q31"}
# (numStages, blockSize): one stage and several, blocks around the 4- and 8-sample unrolls and their tails.
BIQUAD_SIZES = ((1, 0), (1, 1), (1, 4), (2, 3), (2, 8), (3, 5), (1, 16), (4, 17), (2, 33))
RESUME_SIZES = ((1, 1), (2, 3), (1, 4), (3, 9), (2, 18))
INIT_SIZES = (1, 3, 8)
# The q15 and q31 biquads take postShift 1 (coefficients in [-2, 2)) and 2; postShift 0 takes coefficients in [-1, 1).
SHIFTS = (0, 1, 2)
FIXED_KINDS = ("full", "small", "edges")
FLOAT_KINDS = ("unit", "wide")
# Entries whose Helium path reads the coefficients arm_biquad_cascade_df1_mve_init_f32 derives, and the CPUs built
# with Helium, whose goldens come from host_reference/helium_order.
MVE_COEFFICIENTS = {"arm_biquad_cascade_df1_f32"}
HELIUM_CPUS = ("cortex-m55",)
# Non-zero state an init function must clear, by state element type.
SENTINELS = {"f32": 1234.5, "f64": 1234.5, "q15": 0x5A5A, "q31": 0x5A5A5A5A, "q63": 0x5A5A5A5A5A5A5A5A}

LATTICES = {"f32": "arm_iir_lattice_f32", "q15": "arm_iir_lattice_q15", "q31": "arm_iir_lattice_q31"}
LATTICE_SIZES = ((1, 0), (1, 1), (2, 4), (3, 5), (4, 8), (5, 9), (8, 16), (10, 17))
LATTICE_RESUME_SIZES = ((1, 1), (3, 5), (8, 9))

LEVINSON = {"f32": "arm_levinson_durbin_f32", "q31": "arm_levinson_durbin_q31"}
LEVINSON_ORDERS = (1, 2, 3, 4, 5, 7, 8, 9, 16)
LEVINSON_KINDS = ("white", "colored")


def _int(case, key, low, high):
    value = case.values.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise PackError(f"{case.name}: {key} must be an integer in {low}..{high}, got {value!r}")
    return value


def _choice(case, key, allowed):
    value = case.values.get(key)
    if value not in allowed:
        raise PackError(f"{case.name}: {key} must be one of {list(allowed)}, got {value!r}")
    return value


def _quantize(values, suffix, shift=0):
    """Real values in [-2**shift, 2**shift) as Q15 or Q31 coefficients scaled down by 2**shift."""
    if suffix in FLOATS:
        return np.asarray(values, dtype=np.float64).astype(DTYPES[suffix])
    bits = 15 if suffix == "q15" else 31
    info = np.iinfo(DTYPES[suffix])
    scaled = np.round(np.asarray(values, dtype=np.float64) * 2.0 ** (bits - shift))
    if not np.all(np.isfinite(scaled)):
        raise PackError(f"coefficients {values!r} are not finite")
    return np.clip(scaled, info.min, info.max).astype(DTYPES[suffix])


def _signal(case, suffix, kind, n, scale_bits=0):
    """`n` input samples of `suffix`; fixed-point ones scaled down by `scale_bits`."""
    dtype = DTYPES[suffix]
    if suffix in FLOATS:
        if kind == "unit":
            return case.rng.uniform(-1.0, 1.0, n).astype(dtype)
        if kind == "wide":
            return case.rng.uniform(-1.0e3, 1.0e3, n).astype(dtype)
        raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")
    info = np.iinfo(dtype)
    if kind == "full":
        values = case.rng.integers(info.min, info.max, n, endpoint=True, dtype=dtype)
    elif kind == "small":
        values = case.rng.integers(info.min // 256, info.max // 256, n, endpoint=True, dtype=dtype)
    elif kind == "edges":
        values = case.rng.choice(np.array([info.min, info.min + 1, -1, 0, 1, info.max - 1, info.max], dtype=dtype), n)
    else:
        raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")
    return (values >> scale_bits).astype(dtype) if scale_bits else values


def _sections(case, stages, shift):
    """`stages` stable sections as rows of (b0, b1, b2, a1, a2), with a1 and a2 negated as CMSIS-DSP adds them, all in
    [-2**shift, 2**shift)."""
    rows = []
    for _ in range(stages):
        pole_r = case.rng.uniform(0.3, 0.95 if shift else 0.45)
        pole_t = case.rng.uniform(0.05, 0.95) * math.pi
        zero_r = case.rng.uniform(0.2, 1.0)
        zero_t = case.rng.uniform(0.0, 1.0) * math.pi
        gain = case.rng.uniform(0.1, 0.5 if shift else 0.3)
        rows.append((gain, -2.0 * gain * zero_r * math.cos(zero_t), gain * zero_r * zero_r,
                     2.0 * pole_r * math.cos(pole_t), -pole_r * pole_r))
    return np.array(rows, dtype=np.float64)


def _biquad_coefficients(case, suffix, ncoef, stages, shift):
    rows = _quantize(_sections(case, stages, shift), suffix, shift)
    if ncoef == 6:
        rows = np.insert(rows, 1, 0, axis=1)
    return np.ascontiguousarray(rows.reshape(-1))


def _mve_coefficients(coefficients):
    """The coefficients arm_biquad_cascade_df1_mve_init_f32 derives from {b0, b1, b2, a1, a2} per stage: for each
    stage, eight vectors of four lanes, lane l of vector i being row l, column i below, computed in double and
    rounded to float."""
    stages = []
    for b0, b1, b2, a1, a2 in coefficients.astype(np.float64).reshape(-1, 5).tolist():
        rows = [[0.0, 0.0, 0.0, b0, b1, b2, a1, a2], [0.0, 0.0, b0, b1, b2, 0.0, a2, 0.0],
                [0.0, b0, b1, b2, 0.0, 0.0, 0.0, 0.0], [b0, b1, b2, 0.0, 0.0, 0.0, 0.0, 0.0]]
        for i in range(8):
            rows[1][i] = rows[1][i] + a1 * rows[0][i]
            rows[2][i] = rows[2][i] + (a1 * rows[1][i] + a2 * rows[0][i])
            rows[3][i] = rows[3][i] + (a1 * rows[2][i] + a2 * rows[1][i])
        stages.append(np.array(rows, dtype=np.float64).T.astype(np.float32))
    return np.ascontiguousarray(np.concatenate(stages).reshape(-1))


def _sentinel_state(element, count):
    """`count` state words of `element` holding SENTINELS[element], for an init function to clear."""
    if element not in SENTINELS or isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise PackError(f"no sentinel state of {count!r} {element!r} words")
    dtype = np.int64 if element == "q63" else DTYPES[element]
    return np.full(count, SENTINELS[element], dtype=dtype)


def _biquad_state(case, entry, suffix, structure, stages, kind):
    """A state a previous block could have left: samples of the input's range."""
    words = BIQUADS[entry][4] * stages
    scale = 2 if entry in QUARTER_RANGE else 0
    if structure == "df1_32x64":
        x = _signal(case, "q31", "full" if kind == "edges" else kind, 2 * stages, scale).astype(np.int64)
        y = _signal(case, "q31", "full" if kind == "edges" else kind, 2 * stages, scale).astype(np.int64)
        low = case.rng.integers(0, 2 ** 32, 2 * stages, dtype=np.int64)
        y = (y << 32) | low
        return np.stack([x[0::2], x[1::2], y[0::2], y[1::2]], axis=1).reshape(-1).astype(np.int64)
    if suffix in FLOATS:
        return _signal(case, suffix, kind, words)
    return _signal(case, suffix, kind, words, scale)


def biquad(case):
    entry = case.entry
    if entry not in BIQUADS:
        raise PackError(f"{case.name}: {entry} is not a biquad this module generates")
    structure, init, suffix, ncoef, nstate, channels = BIQUADS[entry]
    mode = _choice(case, "mode", ("init", "resume"))
    stages = _int(case, "stages", 1, 255)
    block = _int(case, "block", 0, 4096)
    kind = _choice(case, "values", FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS)
    fixed = suffix not in FLOATS
    shift = _int(case, "shift", 0, 2) if fixed else 0
    if not fixed and "shift" in case.values:
        raise PackError(f"{case.name}: {entry} takes no postShift")
    coefficients = _biquad_coefficients(case, suffix, ncoef, stages, shift)
    scale = 2 if entry in QUARTER_RANGE else 0
    source = _signal(case, suffix, kind, channels * block, scale)
    outputs = {"pDst": channels * block}
    if entry in MVE_COEFFICIENTS and case.target_cpu in HELIUM_CPUS:
        state = (np.zeros(nstate * stages, dtype=DTYPES[suffix]) if mode == "init"
                 else _biquad_state(case, entry, suffix, structure, stages, kind))
        instance = Instance(args={"numStages": stages, "pState": state, "pCoeffs": _mve_coefficients(coefficients)})
    elif mode == "init":
        element = "q63" if structure == "df1_32x64" else suffix
        args = {"numStages": stages, "pCoeffs": coefficients, "pState": _sentinel_state(element, nstate * stages)}
        if fixed:
            args["postShift"] = shift
        instance = Instance(init=init, args=args)
    else:
        state = _biquad_state(case, entry, suffix, structure, stages, kind)
        fields = {"numStages": stages, "pState": state, "pCoeffs": coefficients}
        if fixed:
            fields["postShift"] = shift
        instance = Instance(args=fields)
    return CaseSpec(arrays={"pSrc": source}, outputs=outputs, scalars={"blockSize": block}, instances={"S": instance})


def biquad_init(case):
    entry = case.entry
    if entry not in BIQUAD_INITS:
        raise PackError(f"{case.name}: {entry} is not a biquad init this module generates")
    suffix, ncoef, nstate = BIQUAD_INITS[entry]
    stages = _int(case, "stages", 1, 255)
    fixed = suffix not in FLOATS
    shift = _int(case, "shift", 0, 2) if fixed else 0
    dtype = np.int64 if "32x64" in entry else DTYPES[suffix]
    fields = {"numStages": 0, "pState": np.zeros(1, dtype=dtype), "pCoeffs": np.zeros(1, dtype=DTYPES[suffix])}
    scalars = {"numStages": stages}
    outputs = {"pState": nstate * stages, "S.numStages": 1}
    if fixed:
        fields["postShift"] = 0
        scalars["postShift"] = shift
        outputs["S.postShift"] = 1
    coefficients = _biquad_coefficients(case, suffix, ncoef, stages, shift)
    return CaseSpec(arrays={"pCoeffs": coefficients}, outputs=outputs, scalars=scalars,
                    instances={"S": Instance(args=fields)})


def _lattice_coefficients(case, suffix, stages):
    reflection = case.rng.uniform(-0.9, 0.9, stages)
    ladder = case.rng.uniform(-1.0, 1.0, stages + 1) / (stages + 1)
    return _quantize(reflection, suffix), _quantize(ladder, suffix)


def _lattice_scale(suffix, stages):
    return int(math.ceil(2.0 * math.log2(stages))) if suffix == "q31" and stages > 1 else 0


def lattice(case):
    suffix = case.entry.removeprefix("arm_iir_lattice_")
    if LATTICES.get(suffix) != case.entry:
        raise PackError(f"{case.name}: {case.entry} is not a lattice this module generates")
    mode = _choice(case, "mode", ("init", "resume"))
    stages = _int(case, "stages", 1, 1024)
    block = _int(case, "block", 0, 4096)
    kind = _choice(case, "values", FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS)
    k, v = _lattice_coefficients(case, suffix, stages)
    scale = _lattice_scale(suffix, stages)
    source = _signal(case, suffix, kind, block, scale)
    outputs = {"pDst": block}
    if mode == "init":
        instance = Instance(init=f"arm_iir_lattice_init_{suffix}",
                            args={"numStages": stages, "pkCoeffs": k, "pvCoeffs": v,
                                  "pState": _sentinel_state(suffix, stages + block),
                                  "blockSize": block})
    else:
        state = np.zeros(stages + block, dtype=DTYPES[suffix])
        state[:stages] = _signal(case, suffix, kind, stages, scale)
        instance = Instance(args={"numStages": stages, "pState": state, "pkCoeffs": k, "pvCoeffs": v})
    return CaseSpec(arrays={"pSrc": source}, outputs=outputs, scalars={"blockSize": block},
                    instances={"S": instance})


def lattice_init(case):
    suffix = case.entry.removeprefix("arm_iir_lattice_init_")
    if suffix not in LATTICES:
        raise PackError(f"{case.name}: {case.entry} is not a lattice init this module generates")
    stages = _int(case, "stages", 1, 1024)
    block = _int(case, "block", 0, 4096)
    dtype = DTYPES[suffix]
    k, v = _lattice_coefficients(case, suffix, stages)
    fields = {"numStages": 0, "pState": np.zeros(1, dtype=dtype), "pkCoeffs": np.zeros(1, dtype=dtype),
              "pvCoeffs": np.zeros(1, dtype=dtype)}
    return CaseSpec(arrays={"pkCoeffs": k, "pvCoeffs": v}, outputs={"pState": stages + block},
                    scalars={"numStages": stages, "blockSize": block}, instances={"S": Instance(args=fields)})


def _levinson_solution(phi, order):
    a = np.zeros(order)
    err = phi[0]
    for p in range(order):
        k = (phi[p + 1] - np.dot(a[:p], phi[p:0:-1])) / err
        a[:p] = a[:p] - k * a[:p][::-1]
        a[p] = k
        err *= 1.0 - k * k
    return a, err


def _autocorrelation(case, order, kind):
    """phi[0..order] of filtered noise, phi[0] = 1, whose prediction coefficients are below 0.9 in magnitude."""
    for _ in range(64):
        noise = case.rng.standard_normal(1024)
        if kind == "white":
            signal = noise
        else:
            pole_r = case.rng.uniform(0.3, 0.8)
            pole_t = case.rng.uniform(0.1, 0.9) * math.pi
            signal = np.zeros_like(noise)
            y1 = y2 = 0.0
            for i, x in enumerate(noise):
                y = x + 2.0 * pole_r * math.cos(pole_t) * y1 - pole_r * pole_r * y2
                signal[i], y2, y1 = y, y1, y
        phi = np.array([np.dot(signal[:len(signal) - lag], signal[lag:]) for lag in range(order + 1)])
        phi = phi / phi[0]
        a, err = _levinson_solution(phi, order)
        if np.max(np.abs(a)) < 0.9 and err > 0.05:
            return phi
    raise PackError(f"{case.name}: no autocorrelation with bounded coefficients in 64 draws")


def levinson(case):
    suffix = case.entry.removeprefix("arm_levinson_durbin_")
    if LEVINSON.get(suffix) != case.entry:
        raise PackError(f"{case.name}: {case.entry} is not a Levinson-Durbin entry this module generates")
    order = _int(case, "order", 1, 64)
    kind = _choice(case, "values", LEVINSON_KINDS)
    phi = _autocorrelation(case, order, kind)
    phi = _quantize(phi * 0.5, suffix) if suffix == "q31" else phi.astype(np.float32)
    return CaseSpec(arrays={"phi": phi}, outputs={"a": order, "err": 1}, scalars={"nbCoefs": order})


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    files = {}

    def add(stem, name, entry, **params):
        if entry in functions:
            files.setdefault(f"{FAMILY}/{stem}.yaml", []).append(bm._doc(name, entry, **params))

    for entry, (structure, init, suffix, _, _, _) in BIQUADS.items():
        stem = "biquad_df1" if structure.startswith("df1") else "biquad_df2t"
        op = entry.removeprefix("arm_").lower()
        kinds = FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS
        shifts = (None,) if suffix in FLOATS else SHIFTS
        for kind in kinds:
            for shift in shifts:
                extra = {} if shift is None else {"shift": shift}
                tag = "" if shift is None else f"_s{shift}"
                sizes = BIQUAD_SIZES if shift in (None, 1) else BIQUAD_SIZES[1::3]
                for stages, block in sizes:
                    add(stem, f"{op}_st{stages}_n{block}_{kind}{tag}_init", entry, mode="init", stages=stages,
                        block=block, values=kind, **extra)
                for stages, block in RESUME_SIZES if shift in (None, 1) else RESUME_SIZES[:2]:
                    add(stem, f"{op}_st{stages}_n{block}_{kind}{tag}_resume", entry, mode="resume", stages=stages,
                        block=block, values=kind, **extra)
    for init, (suffix, _, _) in BIQUAD_INITS.items():
        stem = "biquad_df2t" if "df2T" in init else "biquad_df1"
        for stages in INIT_SIZES:
            for shift in (None,) if suffix in FLOATS else (0, 2):
                extra = {} if shift is None else {"shift": shift}
                tag = "" if shift is None else f"_s{shift}"
                add(stem, f"{init.removeprefix('arm_').lower()}_st{stages}{tag}", init, stages=stages, **extra)
    for suffix, entry in LATTICES.items():
        kinds = FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS
        for kind in kinds:
            for stages, block in LATTICE_SIZES:
                add("iir_lattice", f"iir_lattice_{suffix}_st{stages}_n{block}_{kind}_init", entry, mode="init",
                    stages=stages, block=block, values=kind)
            for stages, block in LATTICE_RESUME_SIZES:
                add("iir_lattice", f"iir_lattice_{suffix}_st{stages}_n{block}_{kind}_resume", entry, mode="resume",
                    stages=stages, block=block, values=kind)
        for stages, block in ((1, 0), (3, 5), (8, 16)):
            add("iir_lattice", f"iir_lattice_init_{suffix}_st{stages}_n{block}", f"arm_iir_lattice_init_{suffix}",
                stages=stages, block=block)
    for suffix, entry in LEVINSON.items():
        for kind in LEVINSON_KINDS:
            for order in LEVINSON_ORDERS:
                add("levinson_durbin", f"levinson_durbin_{suffix}_p{order}_{kind}", entry, order=order, values=kind)
    return files


def register(pack):
    pack.generator("filtering_iir.biquad", biquad, entries=list(BIQUADS))
    pack.generator("filtering_iir.biquad_init", biquad_init, entries=list(BIQUAD_INITS))
    pack.generator("filtering_iir.lattice", lattice, entries=list(LATTICES.values()))
    pack.generator("filtering_iir.lattice_init", lattice_init,
                   entries=[f"arm_iir_lattice_init_{s}" for s in LATTICES])
    pack.generator("filtering_iir.levinson", levinson, entries=list(LEVINSON.values()))
    pack.descriptor_source(descriptors)
