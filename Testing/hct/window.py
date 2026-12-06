"""WindowFunctions for helia-core-tester: every window, f64 and f32, recorded from the plain C host reference.

A window takes no input: blockSize is the only parameter and pDst its blockSize samples. Sizes are 0 (the loop
does not run), 1 (the single sample at i = 0), odd and even lengths either side of the Helium widths, and two
long windows of odd and even length. The kernels are scalar on every CPU; the cosine windows call the C
library's cosf and cos, so a target result compares against the host libm's.

There is no float16 window in Source/WindowFunctions.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, PackError

HCT_PACK_API = "1.5"

FAMILY = "WindowFunctions"
PREFIX = "window"
WINDOWS = ("welch", "bartlett", "hamming", "hanning", "nuttall3", "nuttall4", "nuttall3a", "nuttall3b",
           "nuttall4a", "blackman_harris_92db", "nuttall4b", "nuttall4c", "hft90d", "hft95", "hft116d",
           "hft144d", "hft169d", "hft196d", "hft223d", "hft248d")
DTYPES = {"f32": np.float32, "f64": np.float64}
SIZES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 64, 255, 256)
ENTRIES = {f"arm_{w}_{s}": (w, s) for w in WINDOWS for s in DTYPES}
# Cases left out, with the reason; each is a divergence from the plain C reference reported as a kernel defect.
EXCLUDED = {}


def window(case):
    if case.entry not in ENTRIES:
        raise PackError(f"{case.name}: {case.entry} is not a window function")
    n = case.values.get("n")
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= max(SIZES):
        raise PackError(f"{case.name}: n must be an integer in [0, {max(SIZES)}], got {n!r}")
    return CaseSpec(arrays={}, output="pDst", output_count=n, scalars={"blockSize": n})


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    files = {}
    for name in WINDOWS:
        docs = []
        for suffix in DTYPES:
            entry = f"arm_{name}_{suffix}"
            if entry not in functions:
                continue
            for n in SIZES:
                case = f"{PREFIX}_{name}_{suffix}_n{n}"
                if case not in EXCLUDED:
                    docs.append({"schema": "hct/descriptor/1", "name": case, "entry": entry, "params": {"n": n}})
        if docs:
            files[f"{FAMILY}/{name}.yaml"] = docs
    return files


def register(pack):
    pack.generator("window.window", window, entries=list(ENTRIES))
    pack.descriptor_source(descriptors)
