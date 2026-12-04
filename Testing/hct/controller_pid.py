"""PID controllers for helia-core-tester, recorded from the plain C host reference.

One call from a given state: the returned sample and the whole state are compared. The initialisers are compared on
the coefficients they derive and on the state, which resetStateFlag clears; the resets on the state.

arm_pid_instance_q15 keeps A1 and A2 in one packed word with the DSP extension and in two fields without it, so no
case sets or compares them for q15: A1 stays zero. The framework suite ControllerPIDQ15 covers them.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, PackError

HCT_PACK_API = "1.5"

FAMILY = "ControllerFunctions"
DTYPES = {"f32": np.float32, "q31": np.int32, "q15": np.int16}
OPS = ("pid", "pid_init", "pid_reset")
KINDS = ("full", "small", "edges")
DRAWS = 8


def _values(case, dtype, kind, count):
    if dtype is np.float32:
        limit = {"full": 1.0e3, "small": 1.0, "edges": 1.0e6}[kind]
        return case.rng.uniform(-limit, limit, size=count).astype(dtype)
    limits = np.iinfo(dtype)
    if kind == "edges":
        return case.rng.choice(np.array([limits.min, limits.max, 0, -1, 1], dtype=dtype), size=count)
    low, high = (limits.min, limits.max) if kind == "full" else (limits.min // 8, limits.max // 8)
    return case.rng.integers(low, high, size=count, endpoint=True, dtype=dtype)


def pid(case):
    op, suffix = case.entry.removeprefix("arm_").rsplit("_", 1)
    kind = case.values.get("values")
    reset = case.values.get("reset", 0)
    if op not in OPS or suffix not in DTYPES or kind not in KINDS or reset not in (0, 1):
        raise PackError(f"{case.name}: invalid PID configuration")
    dtype = DTYPES[suffix]
    derived = ("A0",) if suffix == "q15" else ("A0", "A1", "A2")
    values = _values(case, dtype, kind, 10)
    fields = dict(zip(("Kp", "Ki", "Kd") + derived, (v.item() for v in values[:6])))
    if suffix == "q15":
        fields["A1"] = 0
    fields["state"] = values[6:9].copy()
    outputs = {"S.state": 3}
    scalars = {}
    if op == "pid":
        outputs["return"] = 1
        scalars["in"] = values[9].item()
    elif op == "pid_init":
        outputs.update({f"S.{name}": 1 for name in derived})
        scalars["resetStateFlag"] = reset
    return CaseSpec(arrays={}, outputs=outputs, scalars=scalars, instances={"S": Instance(args=fields)})


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    docs = []
    for suffix in DTYPES:
        for op in OPS:
            entry = f"arm_{op}_{suffix}"
            if entry not in functions:
                continue
            for kind in KINDS:
                for reset in (0, 1) if op == "pid_init" else (None,):
                    for draw in range(DRAWS if op == "pid" else 2):
                        params = {"values": kind, "draw": draw}
                        if reset is not None:
                            params["reset"] = reset
                        tag = "" if reset is None else f"_r{reset}"
                        docs.append({"schema": "hct/descriptor/1",
                                     "name": f"controller_{op}_{suffix}_{kind}{tag}_{draw}",
                                     "entry": entry, "params": params})
    return {f"{FAMILY}/pid.yaml": docs} if docs else {}


def register(pack):
    pack.generator("controller_pid.pid", pid, entries=[f"arm_{op}_{s}" for op in OPS for s in DTYPES])
    pack.descriptor_source(descriptors)
