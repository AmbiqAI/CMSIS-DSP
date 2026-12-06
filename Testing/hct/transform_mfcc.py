"""MFCCs for helia-core-tester, recorded from the plain C host reference.

Every length has a mel bank whose last filter ends on the Nyquist bin, a Hann window and an orthonormal DCT-II,
built here and handed to the initializer. The coefficients are compared; pSrc and pTmp are scratch the call
overwrites and are not. The generic initializers are used for the edge values and the zero frame, and must reject
an unsupported length.

Not generated: arm_mfcc_f32 on the tone frames ("edges"), which leave most mel bands near the 1e-6 floor of the
log; there the cortex-m55 Helium FFT's rounding, against the plain C one's, moves the coefficients by up to 0.24.
Nor arm_mfcc_f16 but for the unsupported length: see transform.py for the f16 reference.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, PackError

from . import basic_math as bm

HCT_PACK_API = "1.5"

FAMILY = "TransformFunctions"
DTYPES = {"f32": np.float32, "f16": np.float16, "q31": np.int32, "q15": np.int16}
SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096)
BAD_SIZE = 100
KINDS = ("full", "small", "edges", "zero")
SAMPLE_RATE = 16000.0
# (mel filters, DCT outputs) per length; odd counts reach the vector tails.
BANKS = {32: (7, 5), 64: (12, 9)}
DEFAULT_BANK = (20, 13)


def _mel(hz):
    return 1127.0 * np.log1p(hz / 700.0)


def _hz(mel):
    return 700.0 * np.expm1(mel / 1127.0)


def bank(n):
    """filterPos, filterLengths and the concatenated triangular weights of an `n`-point mel bank."""
    nb_mel, nb_dct = BANKS.get(n, DEFAULT_BANK)
    # The last edge is one bin past Nyquist, so the last filter weights the Nyquist bin.
    edges = _hz(np.linspace(0.0, _mel(SAMPLE_RATE / 2.0), nb_mel + 2)) * (n + 2) / SAMPLE_RATE
    positions, lengths, weights = [], [], []
    for i in range(nb_mel):
        left, centre, right = edges[i:i + 3]
        bins = np.arange(int(np.ceil(left)), int(np.floor(right)) + 1)
        rising = (bins - left) / (centre - left)
        falling = (right - bins) / (right - centre)
        w = np.clip(np.minimum(rising, falling), 0.0, 1.0)
        keep = w > 0.0
        bins, w = bins[keep], w[keep]
        if bins.size == 0:
            bins, w = np.array([int(round(centre))]), np.array([1.0])
        positions.append(int(bins[0]))
        lengths.append(int(bins.size))
        weights.append(w)
    if positions[-1] + lengths[-1] - 1 != n // 2:
        raise PackError(f"the {n}-point mel bank does not end on the Nyquist bin")
    return nb_mel, nb_dct, np.array(positions, np.uint32), np.array(lengths, np.uint32), np.concatenate(weights)


def dct(nb_dct, nb_mel):
    j = np.arange(nb_dct)[:, None]
    i = np.arange(nb_mel)[None, :]
    m = np.sqrt(2.0 / nb_mel) * np.cos(np.pi / nb_mel * (i + 0.5) * j)
    m[0, :] /= np.sqrt(2.0)
    return m.reshape(-1)


def hann(n):
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def _coefs(values, dtype):
    if np.issubdtype(dtype, np.floating):
        return values.astype(dtype)
    limits = np.iinfo(dtype)
    scale = float(limits.max) + 1.0
    return np.clip(np.round(values * scale), limits.min, limits.max).astype(dtype)


def _samples(case, suffix, n):
    kind = case.values.get("values")
    dtype = DTYPES[suffix]
    if kind == "zero":
        return np.zeros(n, dtype=dtype)
    if suffix in ("f32", "f16"):
        if kind == "full":
            return case.rng.uniform(-1.0e3, 1.0e3, n).astype(dtype)
        if kind == "small":
            return case.rng.uniform(-1.0e-2, 1.0e-2, n).astype(dtype)
        if kind == "edges":
            t = np.arange(n)
            tone = np.sin(2.0 * np.pi * t * 5.0 / n) + 0.25 * np.cos(2.0 * np.pi * t * (n // 2 - 3) / n)
            return tone.astype(dtype)
    else:
        limits = np.iinfo(dtype)
        if kind == "full":
            return case.rng.integers(limits.min, limits.max, size=n, endpoint=True, dtype=dtype)
        if kind == "small":
            return case.rng.integers(-64, 65, size=n, dtype=dtype)
        if kind == "edges":
            values = np.resize(np.array([limits.min, limits.max, 0, -1, 1], dtype=dtype), n)
            case.rng.shuffle(values)
            return values
    raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")


def _tmp_count(suffix, n):
    # In elements of pTmp: f32 and f16 the RFFT's n; q15 the RFFT's 2n q15 words as q31; q31 its 2n words.
    return {"f32": n, "f16": n, "q15": n + 1, "q31": 2 * n}[suffix]


def mfcc(case):
    suffix = case.entry.removeprefix("arm_mfcc_")
    n = case.values.get("n")
    kind = case.values.get("values")
    if suffix not in DTYPES or n not in SIZES + (BAD_SIZE,) or kind not in KINDS:
        raise PackError(f"{case.name}: invalid MFCC configuration")
    dtype = DTYPES[suffix]
    nb_mel, nb_dct, positions, lengths, weights = bank(256 if n == BAD_SIZE else n)
    window = n if n != BAD_SIZE else 256
    args = {"nbMelFilters": nb_mel, "nbDctOutputs": nb_dct, "dctCoefs": _coefs(dct(nb_dct, nb_mel), dtype),
            "filterPos": positions, "filterLengths": lengths, "filterCoefs": _coefs(weights, dtype),
            "windowCoefs": _coefs(hann(window), dtype)}
    if n == BAD_SIZE:
        instance = Instance(init=f"arm_mfcc_init_{suffix}", args={"fftLen": n, **args},
                            expected_status="ARM_MATH_ARGUMENT_ERROR")
    elif kind in ("edges", "zero"):
        instance = Instance(init=f"arm_mfcc_init_{suffix}", args={"fftLen": n, **args})
    else:
        instance = Instance(init=f"arm_mfcc_init_{n}_{suffix}", args=args)
    tmp_dtype = np.int32 if suffix in ("q15", "q31") else dtype
    count = n if n != BAD_SIZE else 256
    return CaseSpec(arrays={"pSrc": _samples(case, suffix, count),
                            "pTmp": np.zeros(_tmp_count(suffix, count), dtype=tmp_dtype)},
                    outputs={"pDst": nb_dct}, instances={"S": instance})


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    docs = []
    for suffix in DTYPES:
        entry = f"arm_mfcc_{suffix}"
        if entry not in functions:
            continue
        for n in SIZES:
            if f"arm_mfcc_init_{n}_{suffix}" not in functions:
                continue
            for kind in KINDS:
                if (kind == "zero" and n != 256) or (suffix == "f32" and kind == "edges") or suffix == "f16":
                    continue
                doc = bm._doc(f"mfcc_{suffix}_n{n}_{kind}", entry, n=n, values=kind)
                if kind == "zero":
                    doc["degenerate_golden_reason"] = "a zero frame gives the log of the offset in every mel band"
                docs.append(doc)
        if f"arm_mfcc_init_{suffix}" in functions:
            docs.append(bm._doc(f"mfcc_{suffix}_unsupported_length", entry, n=BAD_SIZE, values="full"))
    return {f"{FAMILY}/mfcc.yaml": docs} if docs else {}


def register(pack):
    pack.generator("transform_mfcc.mfcc", mfcc, entries=[f"arm_mfcc_{s}" for s in DTYPES])
    pack.descriptor_source(descriptors)
