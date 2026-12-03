"""Fixed-point RFFT for helia-core-tester, recorded from the plain C host reference.

Inverse transforms use every size-specific initializer, both bit-reversal flags, and full-range,
near-zero and extreme inputs. Both the N-word output and N+2-word in,out input are compared exactly.

Not covered: forward transforms need 2N host output words but only N+2 on Helium; hct couples
output allocation to the number compared. Standalone initializer status and instance fields,
including the generic initializer's unsupported-length error, cannot be checked: hct does not
compare in,out struct fields or accept an error status on a struct operand.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, PackError

from . import basic_math as bm

HCT_PACK_API = "1.4"

FAMILY = "TransformFunctions"
SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
SUFFIXES = ("q15", "q31")
KINDS = ("full", "near_zero", "edges")


def inverse(case):
    suffix = case.entry.removeprefix("arm_rfft_")
    n = case.values.get("n")
    bitrev = case.values.get("bitrev")
    kind = case.values.get("values")
    if suffix not in SUFFIXES or n not in SIZES or bitrev not in (0, 1) or kind not in KINDS:
        raise PackError(f"{case.name}: invalid fixed RFFT configuration")
    dtype = bm.DTYPES[bm.SUFFIXES[suffix]]
    limits = np.iinfo(dtype)
    if kind == "full":
        values = case.rng.integers(limits.min, limits.max, size=n + 2, endpoint=True, dtype=dtype)
    elif kind == "near_zero":
        values = case.rng.integers(-4, 5, size=n + 2, dtype=dtype)
    else:
        values = np.resize(np.array([limits.min, limits.max, 0, -1, 1], dtype=dtype), n + 2)
        case.rng.shuffle(values)
    instance = Instance(init=f"arm_rfft_init_{n}_{suffix}",
                        args={"ifftFlagR": 1, "bitReverseFlag": bitrev})
    return CaseSpec(arrays={"pSrc": values}, outputs={"pDst": n, "pSrc": n + 2},
                    instances={"S": instance})


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    docs = []
    for suffix in SUFFIXES:
        entry = f"arm_rfft_{suffix}"
        for n in SIZES:
            if entry not in functions or f"arm_rfft_init_{n}_{suffix}" not in functions:
                continue
            for bitrev in (0, 1):
                for kind in KINDS:
                    docs.append(bm._doc(f"rfft_fixed_{suffix}_n{n}_inverse_b{bitrev}_{kind}", entry,
                                        n=n, bitrev=bitrev, values=kind))
    return {f"{FAMILY}/rfft_fixed.yaml": docs} if docs else {}


def register(pack):
    pack.generator("transform_rfft_fixed.inverse", inverse, entries=[f"arm_rfft_{s}" for s in SUFFIXES])
    pack.descriptor_source(descriptors)
