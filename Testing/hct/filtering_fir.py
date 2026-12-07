"""FIR filters (direct, fast, decimating, interpolating, lattice, sparse) and the LMS filters for helia-core-tester,
recorded from the plain C host reference.

A process entry runs as the first call of a stream, on the state its init function clears, or ("stream" cases) as
the second. A case makes one entry call, so the second call's instance is given field by field with the state a
first call leaves: the last numTaps-1 inputs (phaseLength-1 for the interpolators) at the start of pState; for the
lattice filters a state of drawn values; for the sparse filters a full circular buffer and a stateIndex inside it;
the LMS filters also take drawn coefficients, as adapted by a first call, and the normalised ones the energy of the
last numTaps inputs and the oldest of them as x0.
The Helium arm_fir_f32, _f16 and _q31 keep temporary data first and the state after it (at blockSize,
8*ceil(blockSize/8) and 8*ceil(blockSize/4) samples; _f16 at 0 for up to 8 taps), so their stream state holds the
history at both places; plain C writes its new input over the second copy before reading it.

Fixed-point inputs are scaled down where the documentation asks it (log2(numTaps) bits for the q31 and fast
kernels, the q31 decimator, the sparse q31 and q15, the LMS q31; log2(phaseLength) for the q31 interpolator;
2*log2(numStages) for the q31 lattice). arm_fir_init_q15 takes an even numTaps of at least 4. Coefficient arrays of
arm_fir_* are zero padded to the vector the Helium kernels read (4, 8 or 16), as their inits document; state
buffers have the size the target's init documents.

The init entries are compared on the state they clear and on the instance fields they set where their instance is
an in,out operand. An init error (blockSize not a multiple of M) is expected through the process entry.

Not covered: 34 cortex-m55 float cases (EXCLUDED), where the Helium arm_fir_f32, _f16 and arm_fir_interpolate_f32
and GCC's vectorized arm_fir_sparse_f32, arm_lms_f32 and arm_lms_norm_f32 sum in another order or unfused;
arm_fir_interpolate_init_*'s error for a numTaps that is not a multiple of L, which is documented as
ARM_MATH_ARGUMENT_ERROR but returned as ARM_MATH_LENGTH_ERROR on every path (EXCLUDED); arm_fir_init_q15's
error for an odd or short numTaps, which only the ARM_MATH_LOOPUNROLL build returns; sparse filters with one tap
(numTaps - 2 wraps and the tap loop runs away on every path); LMS postShift 15 (q15) and 31 (q31), refused, where
the kernels shift the 32-bit acc_h left by 32.
"""

import math
import os
import re

import numpy as np

from helia_core_tester.pack import Buffer, CaseSpec, Instance, PackError

HCT_PACK_API = "1.5"

FAMILY = "FilteringFunctions"
HELIUM_CPU = "cortex-m55"
DTYPES = {"f64": np.float64, "f32": np.float32, "f16": np.float16, "q31": np.int32, "q15": np.int16, "q7": np.int8}
FLOATS = ("f64", "f32", "f16")

FIR = ("f64", "f32", "f16", "q31", "q15", "q7")
FIR_FAST = ("q31", "q15")
DECIMATE = ("f64", "f32", "q31", "q15")
DECIMATE_FAST = ("q31", "q15")
INTERPOLATE = ("f32", "q31", "q15")
LATTICE = ("f32", "q31", "q15")
SPARSE = ("f32", "q31", "q15", "q7")
LMS = ("f32", "q31", "q15")

# Coefficients the Helium arm_fir_* read in whole vectors; the inits document the zero padding.
COEFF_BLOCK = {"f32": 4, "f16": 4, "q31": 4, "q15": 8, "q7": 16}
LMS_MU = {"q31": 0x06666666, "q15": 0x0666}
LMS_NORM_MU = {"f32": 0.1, "q31": 0x10000000, "q15": 0x1000}

FIR_SHAPES = ((1, 1), (1, 4), (2, 5), (3, 3), (4, 4), (5, 7), (7, 8), (8, 16), (9, 17), (15, 15), (16, 33),
              (17, 9), (24, 64), (29, 32), (32, 32), (33, 64), (4, 0))
# Tap counts reaching the Helium arm_fir_q31 and _q7 dispatches FIR_SHAPES leaves out: q31's 25-28 taps and its
# 29-32 taps with a blockSize the 29-32 routine does not take; q7's 49-64 taps and its generic path past 64.
FIR_DISPATCH = {"q31": ((28, 32), (30, 33)), "q7": ((56, 33), (65, 17))}
FIR_STREAM = ((1, 4), (3, 4), (5, 8), (8, 16), (9, 17), (16, 33), (32, 32))
Q15_SHAPES = ((4, 1), (4, 4), (6, 5), (8, 8), (10, 7), (12, 16), (16, 16), (18, 17), (24, 33), (30, 32), (32, 32),
              (34, 64), (4, 0))
Q15_STREAM = ((4, 4), (6, 8), (16, 16), (18, 17), (32, 33))
FIR_INIT = ((1, 1), (4, 4), (5, 7), (16, 33), (33, 64), (4, 0))
Q15_INIT = ((4, 1), (6, 7), (16, 33), (34, 64), (4, 0))
# (numTaps, M, blockSize)
DECIMATE_SHAPES = ((1, 1, 4), (2, 2, 2), (3, 2, 8), (4, 4, 16), (5, 3, 9), (8, 2, 16), (9, 4, 32), (16, 8, 64),
                   (17, 3, 33), (29, 5, 40), (32, 2, 64), (4, 2, 0))
DECIMATE_STREAM = ((5, 2, 8), (16, 4, 32), (9, 3, 33))
DECIMATE_INIT = ((1, 1, 1), (5, 3, 9), (32, 2, 64))
DECIMATE_BAD = (8, 3, 16)
# (L, phaseLength, blockSize)
INTERPOLATE_SHAPES = ((1, 1, 4), (2, 1, 3), (2, 4, 8), (3, 3, 5), (4, 2, 16), (4, 5, 17), (8, 4, 9), (3, 8, 33),
                      (5, 9, 7), (2, 16, 64), (2, 3, 0))
INTERPOLATE_STREAM = ((2, 4, 8), (3, 5, 9), (4, 8, 16))
INTERPOLATE_INIT = ((1, 1, 1), (3, 5, 9), (2, 16, 64))
INTERPOLATE_BAD = (3, 4, 8)
HELIUM_FIR_F32 = (
    "Helium arm_fir_f32 above 8 taps sums each block of 8 taps apart and adds the block sums; plain C sums tap by tap")
HELIUM_FIR_F16 = (
    "Helium arm_fir_f16 above 8 taps sums blocks of 8 taps and keeps their sums in float16; plain C sums tap by tap")
HELIUM_INTERPOLATE_F32 = (
    "Helium arm_fir_interpolate_f32 sums taps in four lanes and adds them across; plain C sums tap by tap")
UNFUSED_AUTOVECTORIZED = (
    "on cortex-m55 GCC vectorizes the plain C loop with VMUL and VADD, unfused, where the host reference fuses")
# Cases left out, with why. The float ones differ from plain C on cortex-m55 only (cortex-m55-dsp and cortex-m4
# match), by a few ULP of the summed terms: the Helium order is not modelled in host_reference/helium_order yet.
HELIUM_FIR_F16_EMPTY = ("Helium arm_fir_f16_1_4_mve at blockSize 0 loads 8 and stores 4 history samples into the "
                        "numTaps - 1 = 3 state words")
EXCLUDED = {
    "fir_interpolate_{s}_l3_p4_b8_argument_error":
        "arm_fir_interpolate_init_* return ARM_MATH_LENGTH_ERROR, not the documented ARM_MATH_ARGUMENT_ERROR",
    "fir_f32_t16_b33_wide": HELIUM_FIR_F32,
    "fir_f32_t16_b33_wide_stream": HELIUM_FIR_F32,
    "fir_f32_t29_b32_wide": HELIUM_FIR_F32,
    "fir_f32_t32_b32_wide": HELIUM_FIR_F32,
    "fir_f32_t32_b32_wide_stream": HELIUM_FIR_F32,
    "fir_f32_t33_b64_wide": HELIUM_FIR_F32,
    "fir_f16_t15_b15_unit": HELIUM_FIR_F16,
    "fir_f16_t4_b0_unit": HELIUM_FIR_F16_EMPTY,
    "fir_f16_t4_b0_wide": HELIUM_FIR_F16_EMPTY,
    "fir_f16_t16_b33_unit": HELIUM_FIR_F16,
    "fir_f16_t16_b33_unit_stream": HELIUM_FIR_F16,
    "fir_f16_t16_b33_wide": HELIUM_FIR_F16,
    "fir_f16_t16_b33_wide_stream": HELIUM_FIR_F16,
    "fir_f16_t24_b64_unit": HELIUM_FIR_F16,
    "fir_f16_t24_b64_wide": HELIUM_FIR_F16,
    "fir_f16_t29_b32_unit": HELIUM_FIR_F16,
    "fir_f16_t29_b32_wide": HELIUM_FIR_F16,
    "fir_f16_t32_b32_unit": HELIUM_FIR_F16,
    "fir_f16_t32_b32_unit_stream": HELIUM_FIR_F16,
    "fir_f16_t32_b32_wide": HELIUM_FIR_F16,
    "fir_f16_t32_b32_wide_stream": HELIUM_FIR_F16,
    "fir_f16_t33_b64_unit": HELIUM_FIR_F16,
    "fir_f16_t33_b64_wide": HELIUM_FIR_F16,
    "fir_f16_t9_b17_unit_stream": HELIUM_FIR_F16,
    "fir_interpolate_f32_l2_p16_b64_wide": HELIUM_INTERPOLATE_F32,
    "fir_interpolate_f32_l2_p4_b8_wide": HELIUM_INTERPOLATE_F32,
    "fir_interpolate_f32_l3_p8_b33_wide": HELIUM_INTERPOLATE_F32,
    "fir_sparse_f32_t16_d40_b33_wide": UNFUSED_AUTOVECTORIZED,
    "lms_f32_t32_b64_wide": UNFUSED_AUTOVECTORIZED,
    "lms_f32_t9_b17_wide_stream": UNFUSED_AUTOVECTORIZED,
    "lms_f32_t9_b33_wide": UNFUSED_AUTOVECTORIZED,
    "lms_norm_f32_t16_b33_wide_stream": UNFUSED_AUTOVECTORIZED,
    "lms_norm_f32_t32_b64_wide": UNFUSED_AUTOVECTORIZED,
    "lms_norm_f32_t8_b17_wide": UNFUSED_AUTOVECTORIZED,
    "lms_norm_f32_t9_b17_wide_stream": UNFUSED_AUTOVECTORIZED,
    "lms_norm_f32_t9_b33_wide": UNFUSED_AUTOVECTORIZED,
}
# (numStages, blockSize)
LATTICE_SHAPES = ((1, 1), (1, 4), (2, 5), (3, 8), (4, 4), (5, 16), (8, 17), (9, 33), (17, 15), (32, 64), (4, 0))
LATTICE_STREAM = ((3, 8), (9, 16), (17, 33))
LATTICE_INIT = (1, 4, 17)
# (numTaps, maxDelay, blockSize)
SPARSE_SHAPES = ((2, 0, 1), (2, 1, 1), (2, 4, 4), (3, 8, 5), (4, 16, 8), (5, 7, 17), (8, 32, 16), (16, 40, 33),
                 (3, 64, 64))
SPARSE_STREAM = ((3, 8, 5), (8, 32, 16), (5, 7, 17))
SPARSE_INIT = ((2, 0, 1), (5, 7, 17), (16, 40, 33))
# (numTaps, blockSize, postShift)
LMS_SHAPES = ((1, 1, 0), (2, 4, 0), (3, 5, 1), (4, 8, 0), (5, 16, 3), (8, 17, 1), (9, 33, 0), (16, 16, 2),
              (32, 64, 0), (4, 0, 0))
LMS_STREAM = ((4, 8, 0), (9, 17, 1), (16, 33, 0))
LMS_INIT = ((1, 1, 0), (9, 33, 1), (32, 64, 3))

_TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "Source", "CommonTables",
                       "arm_common_tables.c")


def _round(value, block):
    return -(-value // block) * block


def _bits(terms):
    return math.ceil(math.log2(terms)) if terms > 1 else 0


def _int(case, key, low, high=0xFFFF):
    value = case.values.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise PackError(f"{case.name}: {key} must be an integer in [{low}, {high}], got {value!r}")
    return value


def _flag(case, key):
    value = case.values.get(key, 0)
    if value not in (0, 1) or isinstance(value, bool):
        raise PackError(f"{case.name}: {key} must be 0 or 1, got {value!r}")
    return value


def _kinds(suffix):
    return ("unit", "wide") if suffix in FLOATS else ("full", "edges")


def _kind(case, suffix):
    kind = case.values.get("values")
    if kind not in _kinds(suffix):
        raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")
    return kind


def _suffix(case, op, allowed):
    prefix = f"arm_{op}_"
    suffix = case.entry[len(prefix):] if case.entry.startswith(prefix) else None
    if suffix not in allowed:
        raise PackError(f"{case.entry} is not an {op} entry this module generates")
    return suffix


def _amplitude(suffix, kind):
    if kind == "unit":
        return 1.0
    return 16.0 if suffix == "f16" else 1.0e3


def _values(case, suffix, kind, count, shift=0):
    dtype = DTYPES[suffix]
    if suffix in FLOATS:
        amp = _amplitude(suffix, kind)
        return case.rng.uniform(-amp, amp, count).astype(dtype)
    info = np.iinfo(dtype)
    if kind == "full":
        values = case.rng.integers(info.min, info.max, count, endpoint=True, dtype=dtype)
    else:
        edges = np.array([info.min, info.min + 1, -1, 0, 1, info.max - 1, info.max], dtype=dtype)
        values = case.rng.choice(edges, count)
    return (values >> shift).astype(dtype)


def _taps(case, suffix, kind, count):
    """Float coefficients are in [-1, 1) whatever the input range: with wide coefficients as well the outputs
    cancel terms of 1e6 and depend on which products the compiler fuses."""
    return _values(case, suffix, "unit" if suffix in FLOATS else kind, count)


def _coefficients(case, suffix, kind, count, block=1):
    values = _taps(case, suffix, kind, count)
    padded = np.zeros(max(_round(count, block), 1), dtype=DTYPES[suffix])
    padded[:count] = values
    return padded


def _zeros(suffix, count):
    return np.zeros(count, dtype=DTYPES[suffix])


def _helium(case):
    return case.target_cpu == HELIUM_CPU


# ---- arm_fir_* -----------------------------------------------------------------------------------------------------

def _fir_layout(suffix, taps, n):
    """(offset of the Helium state, the size covering both layouts)."""
    plain = taps + n - 1
    if suffix == "f32":
        return n, max(plain, _round(taps, 4) + 2 * n - 1)
    if suffix == "f16":
        return _round(n, 8), taps + _round(n, 8) + n - 1
    if suffix == "q31":
        return 2 * _round(n, 4), taps + 2 * _round(n, 4) + n - 1
    if suffix == "q15":
        return 0, taps + n
    return 0, plain


def _fir_state_size(case, suffix, taps, n):
    if suffix == "q15":
        return taps + n
    return _fir_layout(suffix, taps, n)[1] if _helium(case) else taps + n - 1


def _fir_shape(case, suffix):
    taps = _int(case, "taps", 1)
    n = _int(case, "n", 0, 1 << 16)
    if suffix == "q15" and (taps < 4 or taps % 2):
        raise PackError(f"{case.name}: arm_fir_init_q15 takes an even numTaps of at least 4, not {taps}")
    return taps, n


def fir(case):
    fast = case.entry.startswith("arm_fir_fast_")
    suffix = _suffix(case, "fir_fast" if fast else "fir", FIR_FAST if fast else FIR)
    taps, n = _fir_shape(case, suffix)
    kind = _kind(case, suffix)
    shift = _bits(taps) if fast or suffix == "q31" else 0
    coeffs = _coefficients(case, suffix, kind, taps, COEFF_BLOCK.get(suffix, 1))
    src = _values(case, suffix, kind, n, shift)
    if _flag(case, "stream"):
        offset, size = _fir_layout(suffix, taps, n)
        if offset and offset < taps - 1:
            raise PackError(f"{case.name}: the two state layouts overlap for {taps} taps and blockSize {n}")
        history = _values(case, suffix, kind, taps - 1, shift)
        state = _zeros(suffix, size)
        state[:taps - 1] = history
        if offset:
            state[offset:offset + taps - 1] = history
        instance = Instance(args={"numTaps": taps, "pState": state, "pCoeffs": coeffs})
    else:
        instance = Instance(init=f"arm_fir_init_{suffix}",
                            args={"numTaps": taps, "pCoeffs": coeffs,
                                  "pState": Buffer(_fir_state_size(case, suffix, taps, n)), "blockSize": n})
    return CaseSpec(arrays={"pSrc": src}, output="pDst", output_count=n, scalars={"blockSize": n},
                    instances={"S": instance})


def fir_init(case):
    suffix = _suffix(case, "fir_init", FIR)
    taps, n = _fir_shape(case, suffix)
    kind = _kind(case, suffix)
    instance = Instance(args={"numTaps": 0, "pState": Buffer(1), "pCoeffs": _zeros(suffix, 1)})
    return CaseSpec(arrays={"pCoeffs": _coefficients(case, suffix, kind, taps, COEFF_BLOCK.get(suffix, 1))},
                    outputs={"pState": taps + n - 1, "S.numTaps": 1},
                    output_capacities={"pState": _fir_state_size(case, suffix, taps, n)},
                    scalars={"numTaps": taps, "blockSize": n}, instances={"S": instance})


# ---- arm_fir_decimate_* --------------------------------------------------------------------------------------------

def _decimate_shape(case, bad):
    taps = _int(case, "taps", 1)
    m = _int(case, "M", 1, 0xFF)
    n = _int(case, "n", 0, 1 << 16)
    if bool(n % m) != bool(bad):
        raise PackError(f"{case.name}: blockSize {n} {'is' if bad else 'is not'} a multiple of M {m}")
    return taps, m, n


def decimate(case):
    fast = case.entry.startswith("arm_fir_decimate_fast_")
    suffix = _suffix(case, "fir_decimate_fast" if fast else "fir_decimate", DECIMATE_FAST if fast else DECIMATE)
    bad = _flag(case, "bad")
    taps, m, n = _decimate_shape(case, bad)
    kind = _kind(case, suffix)
    shift = _bits(taps) if fast or suffix == "q31" else 0
    coeffs = _taps(case, suffix, kind, taps)
    src = _values(case, suffix, kind, n, shift)
    if _flag(case, "stream"):
        if bad:
            raise PackError(f"{case.name}: a stream case has a valid instance")
        state = _zeros(suffix, taps + n - 1)
        state[:taps - 1] = _values(case, suffix, kind, taps - 1, shift)
        instance = Instance(args={"M": m, "numTaps": taps, "pCoeffs": coeffs, "pState": state})
    else:
        instance = Instance(init=f"arm_fir_decimate_init_{suffix}",
                            args={"numTaps": taps, "M": m, "pCoeffs": coeffs, "pState": Buffer(taps + n - 1),
                                  "blockSize": n},
                            expected_status="ARM_MATH_LENGTH_ERROR" if bad else None)
    return CaseSpec(arrays={"pSrc": src}, output="pDst", output_count=n // m, scalars={"blockSize": n},
                    instances={"S": instance})


def decimate_init(case):
    suffix = _suffix(case, "fir_decimate_init", DECIMATE)
    taps, m, n = _decimate_shape(case, 0)
    instance = Instance(args={"M": 0, "numTaps": 0, "pCoeffs": _zeros(suffix, 1), "pState": Buffer(1)})
    return CaseSpec(arrays={"pCoeffs": _taps(case, suffix, _kind(case, suffix), taps)},
                    outputs={"pState": taps + n - 1, "S.M": 1, "S.numTaps": 1},
                    scalars={"numTaps": taps, "M": m, "blockSize": n}, instances={"S": instance})


# ---- arm_fir_interpolate_* -----------------------------------------------------------------------------------------

def _interpolate_shape(case):
    factor = _int(case, "L", 1, 0xFF)
    phase = _int(case, "phase", 1)
    n = _int(case, "n", 0, 1 << 16)
    bad = _flag(case, "bad")
    taps = factor * phase + bad
    if bad and factor < 2:
        raise PackError(f"{case.name}: every numTaps is a multiple of L 1")
    if taps > 0xFFFF:
        raise PackError(f"{case.name}: numTaps {taps} is not a uint16_t")
    return factor, phase, n, taps, bad


def interpolate(case):
    suffix = _suffix(case, "fir_interpolate", INTERPOLATE)
    factor, phase, n, taps, bad = _interpolate_shape(case)
    kind = _kind(case, suffix)
    shift = _bits(phase) if suffix == "q31" else 0
    coeffs = _taps(case, suffix, kind, taps)
    src = _values(case, suffix, kind, n, shift)
    if _flag(case, "stream"):
        if bad:
            raise PackError(f"{case.name}: a stream case has a valid instance")
        state = _zeros(suffix, phase + n - 1)
        state[:phase - 1] = _values(case, suffix, kind, phase - 1, shift)
        instance = Instance(args={"L": factor, "phaseLength": phase, "pCoeffs": coeffs, "pState": state})
    else:
        instance = Instance(init=f"arm_fir_interpolate_init_{suffix}",
                            args={"L": factor, "numTaps": taps, "pCoeffs": coeffs, "pState": Buffer(phase + n - 1),
                                  "blockSize": n},
                            expected_status="ARM_MATH_ARGUMENT_ERROR" if bad else None)
    return CaseSpec(arrays={"pSrc": src}, output="pDst", output_count=n * factor, scalars={"blockSize": n},
                    instances={"S": instance})


def interpolate_init(case):
    suffix = _suffix(case, "fir_interpolate_init", INTERPOLATE)
    factor, phase, n, taps, bad = _interpolate_shape(case)
    if bad:
        raise PackError(f"{case.name}: an init entry case checks success only")
    instance = Instance(args={"L": 0, "phaseLength": 0, "pCoeffs": _zeros(suffix, 1), "pState": Buffer(1)})
    return CaseSpec(arrays={"pCoeffs": _taps(case, suffix, _kind(case, suffix), taps)},
                    outputs={"pState": phase + n - 1, "S.L": 1, "S.phaseLength": 1},
                    scalars={"L": factor, "numTaps": taps, "blockSize": n}, instances={"S": instance})


# ---- arm_fir_lattice_* ---------------------------------------------------------------------------------------------

def _reflection(case, suffix, kind, count):
    if suffix in FLOATS:
        return case.rng.uniform(-0.99, 0.99, count).astype(DTYPES[suffix])
    return _values(case, suffix, kind, count)


def lattice(case):
    suffix = _suffix(case, "fir_lattice", LATTICE)
    stages = _int(case, "stages", 1)
    n = _int(case, "n", 0, 1 << 16)
    kind = _kind(case, suffix)
    shift = 2 * _bits(stages) if suffix == "q31" else 0
    coeffs = _reflection(case, suffix, kind, stages)
    src = _values(case, suffix, kind, n, shift)
    if _flag(case, "stream"):
        instance = Instance(args={"numStages": stages, "pState": _values(case, suffix, kind, stages, shift),
                                  "pCoeffs": coeffs})
    else:
        instance = Instance(init=f"arm_fir_lattice_init_{suffix}",
                            args={"numStages": stages, "pCoeffs": coeffs, "pState": Buffer(stages)})
    return CaseSpec(arrays={"pSrc": src}, output="pDst", output_count=n, scalars={"blockSize": n},
                    instances={"S": instance})


def lattice_init(case):
    suffix = _suffix(case, "fir_lattice_init", LATTICE)
    stages = _int(case, "stages", 1)
    instance = Instance(args={"numStages": 0, "pState": Buffer(1), "pCoeffs": _zeros(suffix, 1)})
    return CaseSpec(arrays={"pCoeffs": _reflection(case, suffix, _kind(case, suffix), stages)},
                    outputs={"pState": stages}, scalars={"numStages": stages}, instances={"S": instance})


# ---- arm_fir_sparse_* ----------------------------------------------------------------------------------------------

def _sparse_shape(case):
    taps = _int(case, "taps", 2)
    delay = _int(case, "max_delay", 0)
    n = _int(case, "n", 1, 1 << 16)
    if delay + n > 0xFFFF:
        raise PackError(f"{case.name}: stateIndex is a uint16_t, so maxDelay + blockSize must fit one")
    return taps, delay, n


def _delays(case, taps, delay):
    delays = case.rng.integers(0, delay, taps, endpoint=True).astype(np.int32)
    picks = case.rng.permutation(taps)[:2]
    delays[picks[0]], delays[picks[1]] = delay, 0
    return delays


def sparse(case):
    suffix = _suffix(case, "fir_sparse", SPARSE)
    taps, delay, n = _sparse_shape(case)
    kind = _kind(case, suffix)
    shift = _bits(taps) if suffix in ("q31", "q15") else 0
    coeffs = _taps(case, suffix, kind, taps)
    delays = _delays(case, taps, delay)
    size = delay + n
    if _flag(case, "stream"):
        instance = Instance(args={"numTaps": taps, "stateIndex": int(case.rng.integers(0, size)),
                                  "pState": _values(case, suffix, kind, size, shift), "pCoeffs": coeffs,
                                  "maxDelay": delay, "pTapDelay": delays})
    else:
        instance = Instance(init=f"arm_fir_sparse_init_{suffix}",
                            args={"numTaps": taps, "pCoeffs": coeffs, "pState": Buffer(size), "pTapDelay": delays,
                                  "maxDelay": delay, "blockSize": n})
    arrays = {"pSrc": _values(case, suffix, kind, n, shift), "pScratchIn": _zeros(suffix, n)}
    if suffix in ("q15", "q7"):
        arrays["pScratchOut"] = np.zeros(n, dtype=np.int32)
    return CaseSpec(arrays=arrays, output="pDst", output_count=n, scalars={"blockSize": n},
                    instances={"S": instance})


def sparse_init(case):
    suffix = _suffix(case, "fir_sparse_init", SPARSE)
    taps, delay, n = _sparse_shape(case)
    instance = Instance(args={"numTaps": 0, "stateIndex": 0x1234, "pState": Buffer(1), "pCoeffs": _zeros(suffix, 1),
                              "maxDelay": 0, "pTapDelay": np.zeros(1, dtype=np.int32)})
    return CaseSpec(arrays={"pCoeffs": _taps(case, suffix, _kind(case, suffix), taps),
                            "pTapDelay": _delays(case, taps, delay)},
                    outputs={"pState": delay + n, "S.numTaps": 1, "S.stateIndex": 1, "S.maxDelay": 1},
                    scalars={"numTaps": taps, "maxDelay": delay, "blockSize": n}, instances={"S": instance})


# ---- arm_lms_* and arm_lms_norm_* ----------------------------------------------------------------------------------

def _recip_table(suffix):
    with open(_TABLES, encoding="utf-8") as handle:
        text = handle.read()
    name = {"q15": "armRecipTableQ15", "q31": "armRecipTableQ31"}[suffix]
    match = re.search(name + r"\[64\][^{]*\{([^}]*)\}", text)
    if match is None:
        raise PackError(f"{name} is not in {_TABLES}")
    values = [int(v, 16) for v in re.findall(r"0x[0-9A-Fa-f]+", match.group(1))]
    if len(values) != 64:
        raise PackError(f"{name} has {len(values)} entries, not 64")
    return np.array(values, dtype=DTYPES[suffix])


def _lms_shape(case, suffix, norm):
    taps = _int(case, "taps", 1)
    n = _int(case, "n", 0, 1 << 16)
    shift = 0
    if suffix != "f32":
        # 15 (q15) and 31 (q31) make the kernels shift a 32-bit acc_h left by 32, which C leaves undefined.
        shift = _int(case, "post_shift", 0, 14 if suffix == "q15" else 30)
    return taps, n, shift


def _mu(suffix, kind, taps, norm):
    if norm:
        return LMS_NORM_MU[suffix]
    if suffix == "f32":
        return float(np.float32(0.1 / (taps * _amplitude(suffix, kind) ** 2)))
    return LMS_MU[suffix]


def _energy(suffix, window):
    if suffix == "f32":
        return float(np.sum(window.astype(np.float32) ** 2, dtype=np.float32))
    bits = 15 if suffix == "q15" else 31
    total = sum((int(v) * int(v)) >> bits for v in window)
    info = np.iinfo(DTYPES[suffix])
    return max(info.min, min(info.max, total))


def _lms(case, norm):
    op = "lms_norm" if norm else "lms"
    suffix = _suffix(case, op, LMS)
    taps, n, post = _lms_shape(case, suffix, norm)
    kind = _kind(case, suffix)
    shift = _bits(taps) if suffix == "q31" else 0
    coeffs = _taps(case, suffix, kind, taps)
    mu = _mu(suffix, kind, taps, norm)
    fixed = {} if suffix == "f32" else {"postShift": post}
    if _flag(case, "stream"):
        window = _values(case, suffix, kind, taps, shift)
        state = _zeros(suffix, taps + n - 1)
        state[:taps - 1] = window[1:]
        args = {"numTaps": taps, "pState": state, "pCoeffs": coeffs, "mu": mu, **fixed}
        if norm:
            if suffix != "f32":
                args["recipTable"] = _recip_table(suffix)
            args["energy"] = _energy(suffix, window)
            args["x0"] = window[0].item()
        instance = Instance(args=args)
    else:
        instance = Instance(init=f"arm_{op}_init_{suffix}",
                            args={"numTaps": taps, "pCoeffs": coeffs, "pState": Buffer(taps + n - 1), "mu": mu,
                                  "blockSize": n, **fixed})
    arrays = {"pSrc": _values(case, suffix, kind, n, shift), "pRef": _values(case, suffix, kind, n)}
    return CaseSpec(arrays=arrays, outputs={"pOut": n, "pErr": n}, scalars={"blockSize": n},
                    instances={"S": instance})


def lms(case):
    return _lms(case, False)


def lms_norm(case):
    return _lms(case, True)


def _lms_init(case, norm):
    op = "lms_norm" if norm else "lms"
    suffix = _suffix(case, f"{op}_init", LMS)
    taps, n, post = _lms_shape(case, suffix, norm)
    kind = _kind(case, suffix)
    zero = 0.0 if suffix == "f32" else 0
    fields = {"numTaps": 0, "pState": Buffer(1), "pCoeffs": _zeros(suffix, 1), "mu": zero}
    if suffix != "f32":
        fields["postShift"] = 0
    if norm:
        if suffix != "f32":
            fields["recipTable"] = _zeros(suffix, 1)
        fields.update({"energy": zero, "x0": zero})
    scalars = {"numTaps": taps, "mu": _mu(suffix, kind, taps, norm), "blockSize": n}
    if suffix != "f32":
        scalars["postShift"] = post
    return CaseSpec(arrays={"pCoeffs": _taps(case, suffix, kind, taps)}, outputs={"pState": taps + n - 1},
                    scalars=scalars, instances={"S": Instance(args=fields)})


def lms_init(case):
    return _lms_init(case, False)


def lms_norm_init(case):
    return _lms_init(case, True)


# ---- descriptors ---------------------------------------------------------------------------------------------------

def _doc(name, entry, **params):
    return {"schema": "hct/descriptor/1", "name": name, "entry": entry, "params": params}


def _fir_docs():
    docs = []
    for fast in (False, True):
        for suffix in FIR_FAST if fast else FIR:
            op = "fir_fast" if fast else "fir"
            q15 = suffix == "q15"
            plain = Q15_SHAPES if q15 else FIR_SHAPES + (() if fast else FIR_DISPATCH.get(suffix, ()))
            for stream, shapes in ((0, plain), (1, Q15_STREAM if q15 else FIR_STREAM)):
                for kind in _kinds(suffix):
                    for taps, n in shapes:
                        tag = "_stream" if stream else ""
                        docs.append(_doc(f"{op}_{suffix}_t{taps}_b{n}_{kind}{tag}", f"arm_{op}_{suffix}",
                                         taps=taps, n=n, values=kind, stream=stream))
    for suffix in FIR:
        for taps, n in Q15_INIT if suffix == "q15" else FIR_INIT:
            kind = _kinds(suffix)[0]
            docs.append(_doc(f"fir_init_{suffix}_t{taps}_b{n}", f"arm_fir_init_{suffix}", taps=taps, n=n, values=kind))
    return docs


def _decimate_docs():
    docs = []
    for fast in (False, True):
        op = "fir_decimate_fast" if fast else "fir_decimate"
        for suffix in DECIMATE_FAST if fast else DECIMATE:
            entry = f"arm_{op}_{suffix}"
            for stream, shapes in ((0, DECIMATE_SHAPES), (1, DECIMATE_STREAM)):
                for kind in _kinds(suffix):
                    for taps, m, n in shapes:
                        docs.append(_doc(f"{op}_{suffix}_t{taps}_m{m}_b{n}_{kind}{'_stream' if stream else ''}",
                                         entry, taps=taps, M=m, n=n, values=kind, stream=stream))
            taps, m, n = DECIMATE_BAD
            docs.append(_doc(f"{op}_{suffix}_t{taps}_m{m}_b{n}_length_error", entry, taps=taps, M=m, n=n,
                             values=_kinds(suffix)[0], bad=1))
    for suffix in DECIMATE:
        for taps, m, n in DECIMATE_INIT:
            docs.append(_doc(f"fir_decimate_init_{suffix}_t{taps}_m{m}_b{n}", f"arm_fir_decimate_init_{suffix}",
                             taps=taps, M=m, n=n, values=_kinds(suffix)[0]))
    return docs


def _interpolate_docs():
    docs = []
    for suffix in INTERPOLATE:
        entry = f"arm_fir_interpolate_{suffix}"
        for stream, shapes in ((0, INTERPOLATE_SHAPES), (1, INTERPOLATE_STREAM)):
            for kind in _kinds(suffix):
                for factor, phase, n in shapes:
                    docs.append(_doc(f"fir_interpolate_{suffix}_l{factor}_p{phase}_b{n}_{kind}"
                                     f"{'_stream' if stream else ''}", entry, L=factor, phase=phase, n=n,
                                     values=kind, stream=stream))
        factor, phase, n = INTERPOLATE_BAD
        docs.append(_doc(f"fir_interpolate_{suffix}_l{factor}_p{phase}_b{n}_argument_error", entry, L=factor,
                         phase=phase, n=n, values=_kinds(suffix)[0], bad=1))
    for suffix in INTERPOLATE:
        for factor, phase, n in INTERPOLATE_INIT:
            docs.append(_doc(f"fir_interpolate_init_{suffix}_l{factor}_p{phase}_b{n}",
                             f"arm_fir_interpolate_init_{suffix}", L=factor, phase=phase, n=n,
                             values=_kinds(suffix)[0]))
    return docs


def _lattice_docs():
    docs = []
    for suffix in LATTICE:
        for stream, shapes in ((0, LATTICE_SHAPES), (1, LATTICE_STREAM)):
            for kind in _kinds(suffix):
                for stages, n in shapes:
                    docs.append(_doc(f"fir_lattice_{suffix}_s{stages}_b{n}_{kind}{'_stream' if stream else ''}",
                                     f"arm_fir_lattice_{suffix}", stages=stages, n=n, values=kind, stream=stream))
    for suffix in LATTICE:
        for stages in LATTICE_INIT:
            docs.append(_doc(f"fir_lattice_init_{suffix}_s{stages}", f"arm_fir_lattice_init_{suffix}", stages=stages,
                             values=_kinds(suffix)[0]))
    return docs


def _sparse_docs():
    docs = []
    for suffix in SPARSE:
        for stream, shapes in ((0, SPARSE_SHAPES), (1, SPARSE_STREAM)):
            for kind in _kinds(suffix):
                for taps, delay, n in shapes:
                    docs.append(_doc(f"fir_sparse_{suffix}_t{taps}_d{delay}_b{n}_{kind}{'_stream' if stream else ''}",
                                     f"arm_fir_sparse_{suffix}", taps=taps, max_delay=delay, n=n, values=kind,
                                     stream=stream))
    for suffix in SPARSE:
        for taps, delay, n in SPARSE_INIT:
            docs.append(_doc(f"fir_sparse_init_{suffix}_t{taps}_d{delay}_b{n}", f"arm_fir_sparse_init_{suffix}",
                             taps=taps, max_delay=delay, n=n, values=_kinds(suffix)[0]))
    return docs


def _lms_docs(op):
    docs = []

    def params(suffix, taps, n, post, **extra):
        shift = {} if suffix == "f32" else {"post_shift": post}
        tag = "" if suffix == "f32" else f"_p{post}"
        return tag, dict(taps=taps, n=n, **shift, **extra)

    for suffix in LMS:
        for stream, shapes in ((0, LMS_SHAPES), (1, LMS_STREAM)):
            for kind in _kinds(suffix):
                for taps, n, post in shapes:
                    tag, values = params(suffix, taps, n, post, values=kind, stream=stream)
                    docs.append(_doc(f"{op}_{suffix}_t{taps}_b{n}{tag}_{kind}{'_stream' if stream else ''}",
                                     f"arm_{op}_{suffix}", **values))
    for suffix in LMS:
        for taps, n, post in LMS_INIT:
            tag, values = params(suffix, taps, n, post, values=_kinds(suffix)[0])
            docs.append(_doc(f"{op}_init_{suffix}_t{taps}_b{n}{tag}", f"arm_{op}_init_{suffix}", **values))
    return docs


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    files = {}
    for stem, docs in (("fir", _fir_docs()), ("fir_decimate", _decimate_docs()),
                       ("fir_interpolate", _interpolate_docs()), ("fir_lattice", _lattice_docs()),
                       ("fir_sparse", _sparse_docs()), ("lms", _lms_docs("lms")), ("lms_norm", _lms_docs("lms_norm"))):
        excluded = {name.format(s=s) for name in EXCLUDED for s in DTYPES}
        kept = [doc for doc in docs if doc["entry"] in functions and doc["name"] not in excluded]
        if kept:
            files[f"{FAMILY}/{stem}.yaml"] = kept
    return files


def _entries(op, suffixes):
    return [f"arm_{op}_{s}" for s in suffixes]


def register(pack):
    pack.generator("filtering_fir.fir", fir, entries=_entries("fir", FIR) + _entries("fir_fast", FIR_FAST))
    pack.generator("filtering_fir.fir_init", fir_init, entries=_entries("fir_init", FIR))
    pack.generator("filtering_fir.decimate", decimate,
                   entries=_entries("fir_decimate", DECIMATE) + _entries("fir_decimate_fast", DECIMATE_FAST))
    pack.generator("filtering_fir.decimate_init", decimate_init, entries=_entries("fir_decimate_init", DECIMATE))
    pack.generator("filtering_fir.interpolate", interpolate, entries=_entries("fir_interpolate", INTERPOLATE))
    pack.generator("filtering_fir.interpolate_init", interpolate_init,
                   entries=_entries("fir_interpolate_init", INTERPOLATE))
    pack.generator("filtering_fir.lattice", lattice, entries=_entries("fir_lattice", LATTICE))
    pack.generator("filtering_fir.lattice_init", lattice_init, entries=_entries("fir_lattice_init", LATTICE))
    pack.generator("filtering_fir.sparse", sparse, entries=_entries("fir_sparse", SPARSE))
    pack.generator("filtering_fir.sparse_init", sparse_init, entries=_entries("fir_sparse_init", SPARSE))
    pack.generator("filtering_fir.lms", lms, entries=_entries("lms", LMS))
    pack.generator("filtering_fir.lms_init", lms_init, entries=_entries("lms_init", LMS))
    pack.generator("filtering_fir.lms_norm", lms_norm, entries=_entries("lms_norm", LMS))
    pack.generator("filtering_fir.lms_norm_init", lms_norm_init, entries=_entries("lms_norm_init", LMS))
    pack.descriptor_source(descriptors)
