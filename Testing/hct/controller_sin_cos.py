"""Controller sine/cosine for helia-core-tester: one angle and two outputs per case.

Goldens are recorded from the host reference; q31 outputs compare bit for bit with plain C.
Both types cover every table boundary, intermediate angles, quadrants and their neighbors,
and seeded draws over the nominal range. Q31 includes its extrema and the 0xC0300000
derivative-overflow case; f32 also covers signed zero and documented multi-turn angles.
These void functions have no status or state. Host goldens do not test mathematical accuracy.
Non-finite and very large f32 angles are not covered: the kernel converts the reduced angle
to int32, and hct accepts only finite scalars.
"""

import math
import struct

from helia_core_tester.pack import CaseSpec, PackError

HCT_PACK_API = "1.1"
ENTRIES = ("arm_sin_cos_f32", "arm_sin_cos_q31")
STEP = 1 << 23
DRAWS = 16


def sin_cos(case):
    theta = case.values.get("theta")
    if "draw" in case.values:
        if case.entry == ENTRIES[0]:
            theta = float(case.rng.uniform(-180.0, 180.0))
        elif case.entry == ENTRIES[1]:
            theta = int(case.rng.integers(-(1 << 31), 1 << 31))
    if case.entry == ENTRIES[0]:
        if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not math.isfinite(theta):
            raise PackError(f"{case.name}: theta must be a finite f32 angle")
        try:
            theta = struct.unpack("f", struct.pack("f", theta))[0]
        except OverflowError:
            raise PackError(f"{case.name}: theta must be a finite f32 angle") from None
    elif case.entry == ENTRIES[1]:
        if isinstance(theta, bool) or not isinstance(theta, int) or not -(1 << 31) <= theta < 1 << 31:
            raise PackError(f"{case.name}: theta must be a q31 angle")
    else:
        raise PackError(f"{case.entry} is not a controller sin_cos")
    return CaseSpec(arrays={}, outputs={"pSinVal": 1, "pCosVal": 1}, scalars={"theta": theta})


def _doc(entry, tag, **params):
    return {"schema": "hct/descriptor/1", "name": f"controller_sin_cos_{entry[12:]}_{tag}",
            "entry": entry, "params": params}


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    docs = []
    if ENTRIES[0] in functions:
        entry = ENTRIES[0]
        docs.extend(_doc(entry, f"node_{i + 256}", theta=i * 45.0 / 64) for i in range(-256, 257))
        docs.extend(_doc(entry, f"mid_{i + 256}", theta=(i + 0.5) * 45.0 / 64)
                    for i in range(-256, 256, 16))
        for i, angle in enumerate((-180.0, -90.0, 0.0, 90.0, 180.0)):
            for tag, delta in (("below", -2 ** -16), ("above", 2 ** -16)):
                docs.append(_doc(entry, f"quadrant_{i}_{tag}", theta=angle + delta))
        for tag, theta in (("negative_zero", -0.0), ("minus720", -720.0), ("minus360", -360.0),
                           ("plus360", 360.0), ("plus720", 720.0)):
            docs.append(_doc(entry, tag, theta=theta))
        docs.extend(_doc(entry, f"draw_{i}", draw=i) for i in range(DRAWS))
    if ENTRIES[1] in functions:
        entry = ENTRIES[1]
        docs.extend(_doc(entry, f"node_{i + 256}", theta=i * STEP) for i in range(-256, 256))
        docs.extend(_doc(entry, f"mid_{i + 256}", theta=i * STEP + STEP // 2)
                    for i in range(-256, 256, 16))
        for i, angle in enumerate((-(1 << 31), -(1 << 30), 0, 1 << 30)):
            for tag, delta in (("below", -1), ("above", 1)):
                value = angle + delta
                if -(1 << 31) <= value < 1 << 31:
                    docs.append(_doc(entry, f"quadrant_{i}_{tag}", theta=value))
        docs.append(_doc(entry, "max", theta=(1 << 31) - 1))
        docs.append(_doc(entry, "derivative_overflow", theta=-1070596096))
        docs.extend(_doc(entry, f"draw_{i}", draw=i) for i in range(DRAWS))
    return {"ControllerFunctions/sin_cos.yaml": docs} if docs else {}


def register(pack):
    pack.generator("controller_sin_cos.sin_cos", sin_cos, entries=ENTRIES)
    pack.descriptor_source(descriptors)
