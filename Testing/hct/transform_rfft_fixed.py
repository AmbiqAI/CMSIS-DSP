"""Fixed-point RFFT for helia-core-tester, recorded from the plain C host reference.

Forward and inverse transforms use every size-specific initializer, both bit-reversal flags, and full-range,
near-zero and extreme inputs. The generic initializers, whose master twiddle tables are strided where the
size-specific ones are compact, are used at every size on full-range inputs. The output and the in,out input are compared exactly. A forward transform fills
2N output words in plain C but only N+2 on Helium, so N+2 are compared. The generic initializers must reject
an unsupported length.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, PackError

from . import basic_math as bm

HCT_PACK_API = "1.5"

FAMILY = "TransformFunctions"
SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
BAD_SIZE = 100
SUFFIXES = ("q15", "q31")
KINDS = ("full", "near_zero", "edges")


def transform(case):
    suffix = case.entry.removeprefix("arm_rfft_")
    n = case.values.get("n")
    ifft = case.values.get("ifft")
    bitrev = case.values.get("bitrev")
    kind = case.values.get("values")
    generic = case.values.get("generic", 0)
    if (suffix not in SUFFIXES or n not in SIZES + (BAD_SIZE,) or ifft not in (0, 1) or bitrev not in (0, 1)
            or kind not in KINDS or generic not in (0, 1) or isinstance(generic, bool)):
        raise PackError(f"{case.name}: invalid fixed RFFT configuration")
    dtype = bm.DTYPES[bm.SUFFIXES[suffix]]
    limits = np.iinfo(dtype)
    words = n + 2 if ifft else n
    if kind == "full":
        values = case.rng.integers(limits.min, limits.max, size=words, endpoint=True, dtype=dtype)
    elif kind == "near_zero":
        values = case.rng.integers(-4, 5, size=words, dtype=dtype)
    else:
        values = np.resize(np.array([limits.min, limits.max, 0, -1, 1], dtype=dtype), words)
        case.rng.shuffle(values)
    flags = {"ifftFlagR": ifft, "bitReverseFlag": bitrev}
    if n == BAD_SIZE:
        instance = Instance(init=f"arm_rfft_init_{suffix}", args={"fftLenReal": n, **flags},
                            expected_status="ARM_MATH_ARGUMENT_ERROR")
    elif generic:
        instance = Instance(init=f"arm_rfft_init_{suffix}", args={"fftLenReal": n, **flags})
    else:
        instance = Instance(init=f"arm_rfft_init_{n}_{suffix}", args=flags)
    return CaseSpec(arrays={"pSrc": values}, outputs={"pDst": n if ifft else n + 2, "pSrc": words},
                    output_capacities={} if ifft else {"pDst": 2 * n}, instances={"S": instance})


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    docs = []
    for suffix in SUFFIXES:
        entry = f"arm_rfft_{suffix}"
        for n in SIZES:
            if entry not in functions or f"arm_rfft_init_{n}_{suffix}" not in functions:
                continue
            for ifft, direction in enumerate(("forward", "inverse")):
                for bitrev in (0, 1):
                    for kind in KINDS:
                        docs.append(bm._doc(f"rfft_fixed_{suffix}_n{n}_{direction}_b{bitrev}_{kind}", entry,
                                            n=n, ifft=ifft, bitrev=bitrev, values=kind))
                if f"arm_rfft_init_{suffix}" in functions:
                    docs.append(bm._doc(f"rfft_fixed_{suffix}_n{n}_{direction}_b1_full_generic", entry,
                                        n=n, ifft=ifft, bitrev=1, values="full", generic=1))
        if entry in functions and f"arm_rfft_init_{suffix}" in functions:
            docs.append(bm._doc(f"rfft_fixed_{suffix}_unsupported_length", entry,
                                n=BAD_SIZE, ifft=0, bitrev=1, values="full"))
    return {f"{FAMILY}/rfft_fixed.yaml": docs} if docs else {}


def register(pack):
    pack.generator("transform_rfft_fixed.transform", transform, entries=[f"arm_rfft_{s}" for s in SUFFIXES])
    pack.descriptor_source(descriptors)
