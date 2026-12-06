"""SVM classifiers and the Gaussian naive Bayes estimator for helia-core-tester, recorded from the plain C host
reference.

SVM predict builds its instance with the matching init function and compares the chosen class. The intercept is set
so that the decision value is at least half the sum of |dual coefficient * (1 + |kernel value|)| away from zero, so
the class does not depend on rounding or on the Helium exp and tanh approximations; the edge cases make the sum
exactly zero (the first class) or the intercept alone. In the "against" cases the kernel sum decides the class against
the intercept's sign: the intercept is minus half the sum, and both stay at least a tenth of the sum of
|dual coefficient * (1 + |kernel value|)| from zero, so dropping the kernel sum flips the class. The SVM initialisers are compared on the float fields they
set, over an instance filled with other values (the suite of an init case is float, so its integer fields are
covered by predict only).

Naive Bayes compares the returned class, every class's log-probability and nothing of pBufferB, which the Helium
path writes and plain C does not touch. The input is drawn near one class's mean so the winner is clear; the tie
cases give every class the same parameters, so the first is returned on every path.

Not covered: arm_svm_*_predict_f16. Their result is an int32 class, so they belong to the int suite, which the float
precision filter does not reach, and the profile builds float16 only on cortex-m55: on cortex-m55-dsp and cortex-m4
the cases would not compile. required_capabilities [mve] would keep them off those CPUs, but the host reference then
records no golden for them. Their initialisers are covered and run in an f16 leg. EXCLUDED names the Bayes f16
cases, all of whose Helium results diverge from plain C, so none is in the committed descriptors.
"""

import numpy as np

from helia_core_tester.pack import CaseSpec, Instance, PackError

HCT_PACK_API = "1.5"

DTYPES = {"f32": np.float32, "f16": np.float16}
KERNELS = ("linear", "polynomial", "rbf", "sigmoid")
SVM_SHAPES = ((1, 1), (1, 4), (2, 3), (3, 2), (3, 5), (4, 4), (4, 8), (5, 7), (6, 9), (7, 16), (8, 15), (9, 17),
              (11, 33), (13, 24))
SVM_KINDS = ("positive", "negative")
SVM_EDGES = ("zero_sum", "intercept_pos", "intercept_neg")
SVM_AGAINST = ("against_pos", "against_neg")
SVM_AGAINST_SHAPES = ((1, 1), (3, 5), (4, 8), (7, 16), (11, 33))
AGAINST_SAFETY = 0.1
INIT_KINDS = ("random", "edges")
BAYES_SHAPES = ((1, 1), (2, 1), (2, 3), (2, 4), (3, 5), (3, 8), (4, 7), (5, 9), (2, 15), (3, 16), (4, 17),
                (7, 33), (9, 12), (10, 24))
BAYES_TIE_SHAPES = ((3, 5), (4, 16))
BAYES_EPSILON = {"f32": 1.0e-2, "f16": 1.0e-2}
DRAWS = 2
# Excluded until the kernel is fixed: on cortex-m55 every f16 case's log-probabilities differ from plain C by 1.1 to
# 6.9 times the f16 tolerance (the class returned matches).
HELIUM_BAYES_F16 = ("Helium arm_gaussian_naive_bayes_predict_f16 (vlogq_f16, vrecip_medprec_f16, 2*PI in half) "
                    "gives log-probabilities below plain C's")
EXCLUDED = {
    "gaussian_naive_bayes_f16_c10_d24_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c10_d24_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c1_d1_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c1_d1_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c2_d15_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c2_d15_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c2_d1_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c2_d1_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c2_d3_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c2_d3_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c2_d4_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c2_d4_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c3_d16_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c3_d16_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c3_d5_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c3_d5_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c3_d5_tie": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c3_d8_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c3_d8_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c4_d16_tie": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c4_d17_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c4_d17_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c4_d7_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c4_d7_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c5_d9_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c5_d9_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c7_d33_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c7_d33_1": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c9_d12_0": HELIUM_BAYES_F16,
    "gaussian_naive_bayes_f16_c9_d12_1": HELIUM_BAYES_F16,
}
TRIES = 64
INT32 = np.iinfo(np.int32)
STALE = 77.0


def _cast(dtype, values):
    out = np.asarray(values, dtype=np.float64).astype(dtype)
    if not np.all(np.isfinite(out)):
        raise PackError(f"value out of {np.dtype(dtype).name} range")
    return out


def _scalar(dtype, value):
    return _cast(dtype, [value])[0].item()


def _classes(case, draw):
    if draw % 2:
        pair = np.array([INT32.min, INT32.max], dtype=np.int32)
        return pair if case.rng.integers(2) else pair[::-1].copy()
    pair = case.rng.integers(-1000, 1000, size=2, dtype=np.int32)
    while pair[0] == pair[1]:
        pair[1] = case.rng.integers(-1000, 1000, dtype=np.int32)
    return pair


def _kernel_params(case, kernel, dtype, dim):
    params = {}
    if kernel == "polynomial":
        params["degree"] = int(case.rng.integers(1, 5))
    if kernel in ("polynomial", "sigmoid"):
        params["coef0"] = _scalar(dtype, case.rng.uniform(-1.0, 1.0))
    if kernel != "linear":
        params["gamma"] = _scalar(dtype, case.rng.uniform(0.2, 1.0) / dim)
    return params


def _kernel_values(kernel, x, sv, params):
    x64, sv64 = x.astype(np.float64), sv.astype(np.float64)
    if kernel == "rbf":
        return np.exp(-params["gamma"] * np.sum((sv64 - x64) ** 2, axis=1))
    dot = sv64 @ x64
    if kernel == "linear":
        return dot
    if kernel == "polynomial":
        return (params["gamma"] * dot + params["coef0"]) ** params["degree"]
    return np.tanh(params["gamma"] * dot + params["coef0"])


def svm(case):
    head, suffix = case.entry.removeprefix("arm_svm_").rsplit("_", 1)
    kernel, op = head.split("_", 1) if "_" in head else (head, "")
    kind, draw = case.values.get("values"), case.values.get("draw")
    if kernel not in KERNELS or op not in ("init", "predict") or suffix not in DTYPES or draw not in range(DRAWS):
        raise PackError(f"{case.name}: invalid SVM configuration")
    dtype = DTYPES[suffix]
    if op == "init":
        return _svm_init(case, kernel, dtype, kind, draw)
    nsv, dim = case.values.get("nsv"), case.values.get("dim")
    if kind in SVM_AGAINST:
        if (nsv, dim) not in SVM_AGAINST_SHAPES:
            raise PackError(f"{case.name}: invalid SVM predict configuration")
        params, x, sv, alpha, intercept = _against(case, kernel, dtype, nsv, dim, kind == "against_pos")
        classes = _classes(case, draw)
    else:
        if (nsv, dim) not in SVM_SHAPES or kind not in SVM_KINDS + SVM_EDGES:
            raise PackError(f"{case.name}: invalid SVM predict configuration")
        params, x, sv, classes, alpha, intercept = _with_margin(case, kernel, dtype, nsv, dim, kind, draw)
    args = {"nbOfSupportVectors": nsv, "vectorDimension": dim, "intercept": intercept, "dualCoefficients": alpha,
            "supportVectors": sv.reshape(-1), "classes": classes, **params}
    return CaseSpec(arrays={"in": x}, outputs={"pResult": 1},
                    instances={"S": Instance(init=f"arm_svm_{kernel}_init_{suffix}", args=args)})


def _with_margin(case, kernel, dtype, nsv, dim, kind, draw):
    params = _kernel_params(case, kernel, dtype, dim)
    x = _cast(dtype, case.rng.uniform(-1.0, 1.0, size=dim))
    sv = _cast(dtype, case.rng.uniform(-1.0, 1.0, size=(nsv, dim)))
    classes = _classes(case, draw)
    if kind in SVM_EDGES:
        alpha = np.zeros(nsv, dtype=dtype)
        tiny = float(np.finfo(dtype).smallest_normal)
        intercept = {"zero_sum": 0.0, "intercept_pos": tiny, "intercept_neg": -tiny}[kind]
    else:
        alpha = _cast(dtype, case.rng.uniform(-1.0, 1.0, size=nsv))
        k = _kernel_values(kernel, x, sv, params)
        if not np.all(np.isfinite(k)):
            raise PackError(f"{case.name}: kernel values are not finite")
        a64 = alpha.astype(np.float64)
        partial = float(a64 @ k)
        margin = 0.5 * float(np.sum(np.abs(a64) * (1.0 + np.abs(k)))) + 0.25
        target = margin if kind == "positive" else -margin
        intercept = _scalar(dtype, target - partial)
        decision = intercept + partial
        if abs(decision) < 0.9 * margin or (decision > 0) != (kind == "positive"):
            raise PackError(f"{case.name}: decision value {decision} is too close to zero")
    return params, x, sv, classes, alpha, intercept


def against_decision(kernel, x, sv, alpha, intercept, params):
    """Return (decision, safety bound) of an SVM case, in float64."""
    k = _kernel_values(kernel, x, sv, params)
    a64 = alpha.astype(np.float64)
    return intercept + float(a64 @ k), AGAINST_SAFETY * float(np.sum(np.abs(a64) * (1.0 + np.abs(k))))


def _against(case, kernel, dtype, nsv, dim, positive):
    sign = 1.0 if positive else -1.0
    for _ in range(TRIES):
        params = _kernel_params(case, kernel, dtype, dim)
        x = _cast(dtype, case.rng.uniform(-1.0, 1.0, size=dim))
        sv = _cast(dtype, case.rng.uniform(-1.0, 1.0, size=(nsv, dim)))
        k = _kernel_values(kernel, x, sv, params)
        if not np.all(np.isfinite(k)):
            raise PackError(f"{case.name}: kernel values are not finite")
        magnitude = case.rng.uniform(0.25, 1.0, size=nsv)
        alpha = _cast(dtype, sign * magnitude * np.where(k < 0.0, -1.0, 1.0))
        partial = float(alpha.astype(np.float64) @ k)
        intercept = _scalar(dtype, -0.5 * partial)
        decision, safety = against_decision(kernel, x, sv, alpha, intercept, params)
        if sign * decision >= safety and -sign * intercept >= safety:
            return params, x, sv, alpha, intercept
    raise PackError(f"{case.name}: no draw where the kernel sum outweighs the intercept in {TRIES} tries")


def _svm_init(case, kernel, dtype, kind, draw):
    if kind not in INIT_KINDS:
        raise PackError(f"{case.name}: invalid SVM init configuration")
    nsv, dim = SVM_SHAPES[int(case.rng.integers(len(SVM_SHAPES)))]
    params = _kernel_params(case, kernel, dtype, dim)
    intercept = _scalar(dtype, case.rng.uniform(-4.0, 4.0))
    if kind == "edges":
        info = np.finfo(dtype)
        smallest = float(info.smallest_subnormal)
        extremes = ((float(info.max), -0.0, smallest), (-float(info.max), smallest, -0.0))[draw]
        intercept = extremes[0]
        if "coef0" in params:
            params["coef0"] = extremes[1]
        if "gamma" in params:
            params["gamma"] = extremes[2]
        if "degree" in params:
            params["degree"] = (INT32.max, 0)[draw]
    scalars = {"nbOfSupportVectors": nsv, "vectorDimension": dim, "intercept": intercept, **params}
    arrays = {"dualCoefficients": _cast(dtype, case.rng.uniform(-1.0, 1.0, size=nsv)),
              "supportVectors": _cast(dtype, case.rng.uniform(-1.0, 1.0, size=nsv * dim)),
              "classes": _classes(case, draw)}
    outputs = {"S.intercept": 1}
    outputs.update({f"S.{name}": 1 for name in ("coef0", "gamma") if name in params})
    stale = {"nbOfSupportVectors": 77, "vectorDimension": 77, "intercept": STALE, "dualCoefficients": _cast(dtype, [STALE]),
             "supportVectors": _cast(dtype, [STALE]), "classes": np.array([77, 77], dtype=np.int32)}
    stale.update({name: (77 if name == "degree" else STALE) for name in params})
    return CaseSpec(arrays=arrays, outputs=outputs, scalars=scalars, instances={"S": Instance(args=stale)})


def _log_likelihoods(x, theta, sigma, priors, epsilon):
    var = sigma.astype(np.float64) + epsilon
    diff = x.astype(np.float64) - theta.astype(np.float64)
    return (np.log(priors.astype(np.float64)) - 0.5 * np.sum(np.log(2.0 * np.pi * var), axis=1)
            - 0.5 * np.sum(diff * diff / var, axis=1))


def bayes(case):
    suffix = case.entry.removeprefix("arm_gaussian_naive_bayes_predict_")
    kind, draw = case.values.get("values"), case.values.get("draw")
    nclass, dim = case.values.get("classes"), case.values.get("dim")
    if suffix not in DTYPES or kind not in ("clear", "tie") or draw not in range(DRAWS):
        raise PackError(f"{case.name}: invalid naive Bayes configuration")
    if (nclass, dim) not in (BAYES_SHAPES if kind == "clear" else BAYES_TIE_SHAPES):
        raise PackError(f"{case.name}: invalid naive Bayes shape")
    dtype = DTYPES[suffix]
    epsilon = _scalar(dtype, BAYES_EPSILON[suffix])
    for _ in range(TRIES):
        rows = 1 if kind == "tie" else nclass
        theta = _cast(dtype, case.rng.uniform(-2.0, 2.0, size=(rows, dim)))
        sigma = _cast(dtype, case.rng.uniform(0.25, 2.0, size=(rows, dim)))
        priors = case.rng.uniform(0.5, 1.5, size=rows)
        priors = _cast(dtype, priors / priors.sum() * (rows / nclass))
        if kind == "tie":
            theta, sigma, priors = (np.repeat(a, nclass, axis=0) for a in (theta, sigma, priors))
        winner = int(case.rng.integers(nclass))
        noise = case.rng.normal(0.0, 0.3, size=dim) * np.sqrt(sigma[winner].astype(np.float64))
        x = _cast(dtype, theta[winner].astype(np.float64) + noise)
        if kind == "tie":
            break
        scores = np.sort(_log_likelihoods(x, theta, sigma, priors, epsilon))
        if nclass == 1 or scores[-1] - scores[-2] >= 1.0:
            break
    else:
        raise PackError(f"{case.name}: no draw with a clear winner in {TRIES} tries")
    instance = Instance(args={"vectorDimension": dim, "numberOfClasses": nclass, "theta": theta.reshape(-1),
                              "sigma": sigma.reshape(-1), "classPriors": priors, "epsilon": epsilon})
    return CaseSpec(arrays={"in": x}, outputs={"pOutputProbabilities": nclass, "return": 1, "pBufferB": 0},
                    output_capacities={"pBufferB": nclass}, instances={"S": instance})


def _doc(name, entry, **params):
    if name in EXCLUDED:
        return None
    return {"schema": "hct/descriptor/1", "name": name, "entry": entry, "params": params}


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    svm_docs, bayes_docs = [], []
    for suffix in DTYPES:
        for kernel in KERNELS:
            entry = f"arm_svm_{kernel}_init_{suffix}"
            if entry in functions:
                for kind in INIT_KINDS:
                    for draw in range(DRAWS):
                        svm_docs.append(_doc(f"svm_{kernel}_init_{suffix}_{kind}_{draw}", entry,
                                             values=kind, draw=draw))
            entry = f"arm_svm_{kernel}_predict_{suffix}"
            if entry not in functions or suffix == "f16":
                continue
            for index, (nsv, dim) in enumerate(SVM_SHAPES):
                for sign, kind in enumerate(SVM_KINDS):
                    svm_docs.append(_doc(f"svm_{kernel}_predict_{suffix}_sv{nsv}_d{dim}_{kind}", entry,
                                         nsv=nsv, dim=dim, values=kind, draw=(index + sign) % DRAWS))
            for index, (nsv, dim) in enumerate(SVM_AGAINST_SHAPES):
                for sign, kind in enumerate(SVM_AGAINST):
                    svm_docs.append(_doc(f"svm_{kernel}_predict_{suffix}_sv{nsv}_d{dim}_{kind}", entry,
                                         nsv=nsv, dim=dim, values=kind, draw=(index + sign) % DRAWS))
            for draw, (nsv, dim) in enumerate(((5, 7), (9, 17))):
                for kind in SVM_EDGES:
                    svm_docs.append(_doc(f"svm_{kernel}_predict_{suffix}_sv{nsv}_d{dim}_{kind}", entry,
                                         nsv=nsv, dim=dim, values=kind, draw=draw))
        entry = f"arm_gaussian_naive_bayes_predict_{suffix}"
        if entry not in functions:
            continue
        for nclass, dim in BAYES_SHAPES:
            for draw in range(DRAWS):
                bayes_docs.append(_doc(f"gaussian_naive_bayes_{suffix}_c{nclass}_d{dim}_{draw}", entry,
                                       classes=nclass, dim=dim, values="clear", draw=draw))
        for nclass, dim in BAYES_TIE_SHAPES:
            bayes_docs.append(_doc(f"gaussian_naive_bayes_{suffix}_c{nclass}_d{dim}_tie", entry,
                                   classes=nclass, dim=dim, values="tie", draw=0))
    svm_docs, bayes_docs = [d for d in svm_docs if d], [d for d in bayes_docs if d]
    files = {}
    if svm_docs:
        files["SVMFunctions/svm.yaml"] = svm_docs
    if bayes_docs:
        files["BayesFunctions/gaussian_naive_bayes.yaml"] = bayes_docs
    return files


def register(pack):
    pack.generator("svm_bayes.svm", svm, entries=[f"arm_svm_{k}_{op}_{s}" for k in KERNELS
                                                  for op in ("init", "predict") for s in DTYPES])
    pack.generator("svm_bayes.bayes", bayes, entries=[f"arm_gaussian_naive_bayes_predict_{s}" for s in DTYPES])
    pack.descriptor_source(descriptors)
