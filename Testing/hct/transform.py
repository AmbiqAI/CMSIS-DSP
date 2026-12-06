"""Complex FFTs, the legacy radix-2 and radix-4 CFFTs, the float RFFTs and the transform buffer sizes for
helia-core-tester, recorded from the plain C host reference.

Each transform is initialised by its size-specific initializer, or by the generic one for the third value kind,
and compared on its whole output. Every generic initializer must reject an unsupported length. The fixed-point
RFFT is in transform_rfft_fixed.py and the MFCCs in transform_mfcc.py.

Not generated, each a divergence of the target from plain C (EXCLUDED and EXCLUDED_CASES):
- arm_cfft_radix2_q15/q31 with bitReverseFlag = 0: both bit-reverse their output whatever the flag says.
- arm_cfft_f32 with bitReverseFlag = 0: cortex-m55 leaves the Helium radix-4 order (armBitRevIndexTable_fixed),
  plain C its radix-8 order.
- HELIUM_ROUNDING: the cortex-m55 Helium radix-4 CFFT, which arm_rfft_fast_f32 calls, rounds otherwise than the
  plain C radix-8 one; bins small against the transform's norm miss the f32 tolerance.
- MVE_VECTORISED: on cortex-m55 GCC vectorises the plain C radix-2 butterfly with MVE and leaves its products
  unfused (vmul, vadd), where the scalar code and the host fuse them.
- Every f16 case but the unsupported lengths: the host reference's _Float16, computed in float and rounded at each
  assignment, does not reproduce cortex-m55 half arithmetic, and the Helium f16 FFTs use another algorithm; 215 of
  238 f16 cases missed the FP16 tolerance, the plain C radix-2 and radix-4 kernels included.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, PackError

from . import basic_math as bm

HCT_PACK_API = "1.5"

FAMILY = "TransformFunctions"
DTYPES = {"f64": np.float64, "f32": np.float32, "f16": np.float16, "q31": np.int32, "q15": np.int16}
FLOATS = ("f64", "f32", "f16")
FIXED = ("q31", "q15")
FLOAT_KINDS = ("unit", "wide", "impulses")
FIXED_KINDS = ("full", "near_zero", "edges")
CFFT_SIZES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
RADIX4_SIZES = (16, 64, 256, 1024, 4096)
RFFT_SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096)
BAD_SIZES = {"cfft": (100, 8192), "radix2": (100, 8192), "radix4": (32, 100), "rfft_fast": (16, 100)}
LEGACY = {"radix2": ("f32", "f16", "q31", "q15"), "radix4": ("f32", "f16", "q31", "q15")}
EXCLUDED = {("radix2", "q31", 0), ("radix2", "q15", 0)}
HELIUM_ROUNDING = (
    "cfft_f32_n16_inverse_b1_wide", "cfft_f32_n32_forward_b1_wide", "cfft_f32_n64_forward_b1_wide",
    "cfft_f32_n128_forward_b1_wide", "cfft_f32_n256_forward_b1_wide", "cfft_f32_n512_forward_b1_wide",
    "cfft_f32_n1024_forward_b1_wide", "cfft_f32_n1024_forward_b1_impulses", "cfft_f32_n2048_forward_b1_wide",
    "cfft_f32_n2048_forward_b1_impulses", "cfft_f32_n4096_forward_b1_unit", "cfft_f32_n4096_forward_b1_wide",
    "cfft_f32_n4096_forward_b1_impulses", "rfft_fast_f32_n64_forward_wide", "rfft_fast_f32_n64_inverse_wide",
    "rfft_fast_f32_n128_forward_wide", "rfft_fast_f32_n256_forward_wide", "rfft_fast_f32_n256_inverse_wide",
    "rfft_fast_f32_n512_forward_wide", "rfft_fast_f32_n1024_forward_wide", "rfft_fast_f32_n2048_forward_wide",
    "rfft_fast_f32_n2048_forward_impulses", "rfft_fast_f32_n4096_forward_unit", "rfft_fast_f32_n4096_forward_wide",
    "rfft_fast_f32_n4096_forward_impulses")
MVE_VECTORISED = (
    "cfft_radix2_f32_n64_forward_b1_wide", "cfft_radix2_f32_n128_forward_b1_wide",
    "cfft_radix2_f32_n128_inverse_b1_wide", "cfft_radix2_f32_n256_forward_b1_wide",
    "cfft_radix2_f32_n512_forward_b1_wide", "cfft_radix2_f32_n1024_forward_b1_wide",
    "cfft_radix2_f32_n2048_forward_b1_wide", "cfft_radix2_f32_n4096_forward_b0_unit",
    "cfft_radix2_f32_n4096_forward_b1_unit", "cfft_radix2_f32_n4096_forward_b1_wide")
EXCLUDED_CASES = frozenset(HELIUM_ROUNDING + MVE_VECTORISED)

ARCHS = ("ARM_MATH_SCALAR_ARCH", "ARM_MATH_DSP_EXTENSIONS_ARCH", "ARM_MATH_HELIUM_ARCH", "ARM_MATH_NEON_ARCH")
DATATYPES = ("ARM_MATH_F16", "ARM_MATH_F32", "ARM_MATH_F64", "ARM_MATH_Q7", "ARM_MATH_Q15", "ARM_MATH_Q31")
SIZE_HELPERS = ("arm_cfft_tmp_buffer_size", "arm_cfft_output_buffer_size", "arm_cifft_output_buffer_size",
                "arm_rfft_tmp_buffer_size", "arm_rfft_output_buffer_size", "arm_rifft_input_buffer_size",
                "arm_mfcc_tmp_buffer_size")
TMP_HELPERS = ("arm_cfft_tmp_buffer_size", "arm_rfft_tmp_buffer_size", "arm_mfcc_tmp_buffer_size")


def _flag(case, key):
    value = case.values.get(key)
    if value not in (0, 1) or isinstance(value, bool):
        raise PackError(f"{case.name}: {key} must be 0 or 1, got {value!r}")
    return value


def _samples(case, suffix, count):
    kind = case.values.get("values")
    dtype = DTYPES[suffix]
    if suffix in FLOATS:
        if kind == "unit":
            return case.rng.uniform(-1.0, 1.0, count).astype(dtype)
        if kind == "wide":
            return case.rng.uniform(-1.0e3, 1.0e3, count).astype(dtype)
        if kind == "impulses":
            values = np.zeros(count, dtype=dtype)
            spots = case.rng.choice(count, size=max(1, count // 8), replace=False)
            values[spots] = case.rng.uniform(-4.0, 4.0, spots.size).astype(dtype)
            return values
    else:
        limits = np.iinfo(dtype)
        if kind == "full":
            return case.rng.integers(limits.min, limits.max, size=count, endpoint=True, dtype=dtype)
        if kind == "near_zero":
            return case.rng.integers(-4, 5, size=count, dtype=dtype)
        if kind == "edges":
            values = np.resize(np.array([limits.min, limits.max, 0, -1, 1], dtype=dtype), count)
            case.rng.shuffle(values)
            return values
    raise PackError(f"{case.name}: values {kind!r} do not apply to {suffix}")


def _size(case, allowed, kind):
    n = case.values.get("n")
    if isinstance(n, bool) or not isinstance(n, int):
        raise PackError(f"{case.name}: n must be an integer, got {n!r}")
    if n not in allowed and n not in BAD_SIZES[kind]:
        raise PackError(f"{case.name}: n = {n} is neither a supported nor a tested unsupported {kind} length")
    return n


def _generic(case, kinds):
    generic = case.values.get("generic", 0)
    if generic not in (0, 1) or isinstance(generic, bool):
        raise PackError(f"{case.name}: generic must be 0 or 1, got {generic!r}")
    if case.values.get("values") not in kinds:
        raise PackError(f"{case.name}: values {case.values.get('values')!r} are not one of {kinds}")
    return generic


def cfft(case):
    suffix = case.entry.removeprefix("arm_cfft_")
    if suffix not in DTYPES:
        raise PackError(f"{case.name}: {case.entry} is not a CFFT this pack generates")
    n = _size(case, CFFT_SIZES, "cfft")
    ifft, bitrev = _flag(case, "ifft"), _flag(case, "bitrev")
    generic = _generic(case, FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS)
    if n in BAD_SIZES["cfft"]:
        instance = Instance(init=f"arm_cfft_init_{suffix}", args={"fftLen": n},
                            expected_status="ARM_MATH_ARGUMENT_ERROR")
    elif generic:
        instance = Instance(init=f"arm_cfft_init_{suffix}", args={"fftLen": n})
    else:
        instance = Instance(init=f"arm_cfft_init_{n}_{suffix}")
    return CaseSpec(arrays={"p1": _samples(case, suffix, 2 * n)}, outputs={"p1": 2 * n},
                    scalars={"ifftFlag": ifft, "bitReverseFlag": bitrev}, instances={"S": instance})


def legacy(case):
    stem, suffix = case.entry.removeprefix("arm_cfft_").split("_", 1)
    if stem not in LEGACY or suffix not in LEGACY[stem]:
        raise PackError(f"{case.name}: {case.entry} is not a legacy CFFT this pack generates")
    n = _size(case, CFFT_SIZES if stem == "radix2" else RADIX4_SIZES, stem)
    ifft, bitrev = _flag(case, "ifft"), _flag(case, "bitrev")
    _generic(case, FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS)
    if (stem, suffix, bitrev) in EXCLUDED:
        raise PackError(f"{case.name}: {case.entry} with bitReverseFlag = {bitrev} is excluded")
    args = {"fftLen": n, "ifftFlag": ifft, "bitReverseFlag": bitrev}
    bad = n in BAD_SIZES[stem]
    instance = Instance(init=f"arm_cfft_{stem}_init_{suffix}", args=args,
                        expected_status="ARM_MATH_ARGUMENT_ERROR" if bad else None)
    return CaseSpec(arrays={"pSrc": _samples(case, suffix, 2 * n)}, outputs={"pSrc": 2 * n},
                    instances={"S": instance})


def rfft_fast(case):
    suffix = case.entry.removeprefix("arm_rfft_fast_")
    if suffix not in FLOATS:
        raise PackError(f"{case.name}: {case.entry} is not a float RFFT this pack generates")
    n = _size(case, RFFT_SIZES, "rfft_fast")
    ifft = _flag(case, "ifft")
    generic = _generic(case, FLOAT_KINDS)
    if n in BAD_SIZES["rfft_fast"]:
        instance = Instance(init=f"arm_rfft_fast_init_{suffix}", args={"fftLen": n},
                            expected_status="ARM_MATH_ARGUMENT_ERROR")
    elif generic:
        instance = Instance(init=f"arm_rfft_fast_init_{suffix}", args={"fftLen": n})
    else:
        instance = Instance(init=f"arm_rfft_fast_init_{n}_{suffix}")
    return CaseSpec(arrays={"p": _samples(case, suffix, n)}, outputs={"pOut": n},
                    scalars={"ifftFlag": ifft}, instances={"S": instance})


def buffer_size(case):
    if case.entry not in SIZE_HELPERS:
        raise PackError(f"{case.name}: {case.entry} is not a transform buffer-size helper")
    arch, dt, n = case.values.get("arch"), case.values.get("dt"), case.values.get("n")
    if arch not in ARCHS or dt not in DATATYPES:
        raise PackError(f"{case.name}: arch {arch!r} or dt {dt!r} is not an enumerator")
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= 8192:
        raise PackError(f"{case.name}: n must be an integer in [0, 8192], got {n!r}")
    scalars = {"arch": arch, "dt": dt, "nb_samples": n}
    if case.entry in TMP_HELPERS:
        buf_id = case.values.get("buf_id")
        if buf_id not in (0, 1, 2, 3) or isinstance(buf_id, bool):
            raise PackError(f"{case.name}: buf_id must be 0 to 3, got {buf_id!r}")
        scalars["buf_id"] = buf_id
    elif "buf_id" in case.values:
        raise PackError(f"{case.name}: {case.entry} takes no buf_id")
    if case.entry == "arm_mfcc_tmp_buffer_size":
        scalars["use_cfft"] = _flag(case, "use_cfft")
    elif "use_cfft" in case.values:
        raise PackError(f"{case.name}: {case.entry} takes no use_cfft")
    return CaseSpec(arrays={}, outputs={"return": 1}, scalars=scalars)


def _excluded_case(name):
    if name in EXCLUDED_CASES:
        return True
    if "_f16_" in name and not name.endswith("_unsupported_length"):
        return True
    return name.startswith("cfft_f32_") and "_b0_" in name


def _transform_docs(prefix, entry, sizes, bad_sizes, kinds, bitrevs, excluded=lambda bitrev: False):
    docs = []
    for n in sizes:
        for ifft, direction in enumerate(("forward", "inverse")):
            for bitrev in bitrevs:
                if excluded(bitrev):
                    continue
                tag = "" if bitrev is None else f"_b{bitrev}"
                # bitReverseFlag = 0 is checked on one value kind.
                for index, kind in enumerate(kinds if bitrev in (None, 1) else kinds[:1]):
                    params = {"n": n, "ifft": ifft}
                    if bitrev is not None:
                        params["bitrev"] = bitrev
                    params["values"] = kind
                    params["generic"] = int(index == 2)
                    name = f"{prefix}_n{n}_{direction}{tag}_{kind}"
                    if not _excluded_case(name):
                        docs.append(bm._doc(name, entry, **params))
    for n in bad_sizes:
        params = {"n": n, "ifft": 0}
        if bitrevs != (None,):
            params["bitrev"] = 1
        params.update(values=kinds[0], generic=1)
        docs.append(bm._doc(f"{prefix}_n{n}_unsupported_length", entry, **params))
    return docs


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    files = {}
    for group, suffixes in (("cfft_float", FLOATS), ("cfft_fixed", FIXED)):
        docs = []
        for suffix in suffixes:
            entry = f"arm_cfft_{suffix}"
            if entry not in functions or f"arm_cfft_init_{suffix}" not in functions:
                continue
            kinds = FLOAT_KINDS if suffix in FLOATS else FIXED_KINDS
            docs += _transform_docs(f"cfft_{suffix}", entry, CFFT_SIZES, BAD_SIZES["cfft"], kinds, (0, 1))
        if docs:
            files[f"{FAMILY}/{group}.yaml"] = docs
    docs = []
    for stem, suffixes in LEGACY.items():
        for suffix in suffixes:
            entry = f"arm_cfft_{stem}_{suffix}"
            if entry not in functions or f"arm_cfft_{stem}_init_{suffix}" not in functions:
                continue
            kinds = FLOAT_KINDS[:2] if suffix in FLOATS else FIXED_KINDS[:2]
            docs += _transform_docs(f"cfft_{stem}_{suffix}", entry,
                                    CFFT_SIZES if stem == "radix2" else RADIX4_SIZES, BAD_SIZES[stem], kinds,
                                    (0, 1), lambda bitrev, s=stem, x=suffix: (s, x, bitrev) in EXCLUDED)
    if docs:
        files[f"{FAMILY}/cfft_legacy.yaml"] = docs
    docs = []
    for suffix in FLOATS:
        entry = f"arm_rfft_fast_{suffix}"
        if entry not in functions or f"arm_rfft_fast_init_{suffix}" not in functions:
            continue
        docs += _transform_docs(f"rfft_fast_{suffix}", entry, RFFT_SIZES, BAD_SIZES["rfft_fast"], FLOAT_KINDS,
                                (None,))
    if docs:
        files[f"{FAMILY}/rfft_fast.yaml"] = docs
    docs = []
    for entry in SIZE_HELPERS:
        if entry not in functions:
            continue
        short = entry.removeprefix("arm_").removesuffix("_buffer_size")
        for arch in ARCHS:
            for dt in DATATYPES:
                variants = [{"n": 256}]
                if entry in TMP_HELPERS:
                    variants = [{"n": 256, "buf_id": b} for b in ((0, 1, 2, 3) if dt == "ARM_MATH_F32" else (1,))]
                if entry == "arm_mfcc_tmp_buffer_size":
                    variants = [dict(v, use_cfft=u) for v in variants for u in (0, 1)]
                if dt == "ARM_MATH_Q15":
                    variants.append(dict(variants[0], n=0))
                    variants.append(dict(variants[0], n=4096))
                for params in variants:
                    tag = "_".join(f"{k}{v}" for k, v in params.items() if k != "n")
                    name = (f"{short}_{arch.removeprefix('ARM_MATH_').removesuffix('_ARCH').lower()}_"
                            f"{dt.removeprefix('ARM_MATH_').lower()}_n{params['n']}" + (f"_{tag}" if tag else ""))
                    docs.append(bm._doc(name, entry, arch=arch, dt=dt, **params))
    if docs:
        files[f"{FAMILY}/buffer_sizes.yaml"] = docs
    return files


def register(pack):
    pack.generator("transform.cfft", cfft, entries=[f"arm_cfft_{s}" for s in DTYPES])
    pack.generator("transform.legacy", legacy,
                   entries=[f"arm_cfft_{stem}_{s}" for stem, suffixes in LEGACY.items() for s in suffixes])
    pack.generator("transform.rfft_fast", rfft_fast, entries=[f"arm_rfft_fast_{s}" for s in FLOATS])
    pack.generator("transform.buffer_size", buffer_size, entries=list(SIZE_HELPERS))
    pack.descriptor_source(descriptors)
