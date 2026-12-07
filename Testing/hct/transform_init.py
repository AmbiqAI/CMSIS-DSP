"""Transform initialisers called as entries, for helia-core-tester, recorded from the plain C host reference.

Every size-specific and generic CFFT, float RFFT, fixed-point RFFT and MFCC initialiser, and the legacy radix-2
and radix-4 ones, at every supported length. Each case checks the call succeeds and compares the value fields it
sets: lengths, flags, twiddle strides, bit-reversal table lengths, 1/N. Pointer fields cannot be compared against a
host golden; the tables they select are proven by the processing cases of transform.py, transform_rfft_fixed.py and
transform_mfcc.py, which use these initialisers as their instance init, but for the f16 radix-2 and radix-4
ones, whose processing cases are not generated (see transform.py). Unsupported lengths are checked there too. Before the call, the instance is set up
by the generic initialiser at another length with the opposite flags, so a field the entry fails to write differs.

Not compared: bitRevLength of the f32 CFFT instance (also inside the RFFT and MFCC ones), which the cortex-m55
Helium initialiser takes from the radix-4 table (armBitRevIndexTable_fixed) and plain C from the radix-8 one. The
float radix-2 and radix-4 instances compare onebyfftLen only: a case compares fields of one suite.

Not generated: the f16 CFFT, RFFT and MFCC initialisers (arm_cfft_init_f16, arm_cfft_init_<n>_f16,
arm_rfft_fast_init_f16, arm_rfft_fast_init_<n>_f16, arm_mfcc_init_f16, arm_mfcc_init_<n>_f16). Their compared fields
are integers, so the cases are in the int suite, which hct does not filter by float precision; cortex-m55-dsp
(fp16_execution in hct, DISABLEFLOAT16 in this build) would build them and fail to compile (see support.py).
"""

from helia_core_tester.pack import CaseSpec, Instance, PackError

from . import basic_math as bm
from . import transform_mfcc as tm

HCT_PACK_API = "1.5"

FAMILY = "TransformFunctions"
CFFT_SIZES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
RFFT_FAST_SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096)
RFFT_SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
MFCC_SIZES = RFFT_FAST_SIZES
RADIX_SIZES = {"radix2": CFFT_SIZES, "radix4": (16, 64, 256, 1024, 4096)}
SUFFIXES = {
    "cfft": ("f64", "f32", "q31", "q15"),
    "rfft_fast": ("f64", "f32"),
    "rfft": ("q31", "q15"),
    "mfcc": ("f32", "q31", "q15"),
    "radix2": ("f32", "f16", "q31", "q15"),
    "radix4": ("f32", "f16", "q31", "q15"),
}
SIZES = {"cfft": CFFT_SIZES, "rfft_fast": RFFT_FAST_SIZES, "rfft": RFFT_SIZES, "mfcc": MFCC_SIZES, **RADIX_SIZES}
FIELDS = {
    "cfft": ("fftLen", "bitRevLength"),
    "rfft_fast": ("fftLenRFFT",),
    "rfft": ("fftLenReal", "ifftFlagR", "bitReverseFlagR", "twidCoefRModifier"),
    "mfcc": ("fftLen", "nbMelFilters", "nbDctOutputs"),
    "radix_fixed": ("fftLen", "ifftFlag", "bitReverseFlag", "twidCoefModifier", "bitRevFactor"),
    "radix_float": ("onebyfftLen",),
}
FLOATS = ("f64", "f32", "f16")


def _entry(kind, suffix, n, generic):
    if kind in RADIX_SIZES:
        return f"arm_cfft_{kind}_init_{suffix}"
    return f"arm_{kind}_init_{suffix}" if generic else f"arm_{kind}_init_{n}_{suffix}"


def _parse(case):
    """(kind, suffix, generic) of the entry, which must agree with the case's n."""
    kind, n, generic = case.values.get("kind"), case.values.get("n"), case.values.get("generic")
    if kind not in SUFFIXES:
        raise PackError(f"{case.name}: kind {kind!r} is not one of {sorted(SUFFIXES)}")
    if isinstance(n, bool) or not isinstance(n, int) or n not in SIZES[kind]:
        raise PackError(f"{case.name}: n = {n!r} is not a supported {kind} length")
    if generic not in (0, 1) or isinstance(generic, bool) or (kind in RADIX_SIZES and not generic):
        raise PackError(f"{case.name}: generic must be 0 or 1 (1 for {kind}), got {generic!r}")
    suffix = case.entry.rsplit("_", 1)[-1]
    if suffix not in SUFFIXES[kind] or case.entry != _entry(kind, suffix, n, generic):
        raise PackError(f"{case.name}: {case.entry} is not the {kind} initialiser for n = {n}, generic = {generic}")
    return kind, suffix, n, generic


def _flags(case):
    ifft, bitrev = case.values.get("ifft"), case.values.get("bitrev")
    if ifft not in (0, 1) or bitrev not in (0, 1) or isinstance(ifft, bool) or isinstance(bitrev, bool):
        raise PackError(f"{case.name}: ifft and bitrev must be 0 or 1, got {ifft!r}, {bitrev!r}")
    return ifft, bitrev


def _pre_init(kind, suffix, n, scalars, arrays):
    """The generic initialiser at another length and the opposite flags, so a field the entry leaves unwritten
    keeps a value it would not have set."""
    other = SIZES[kind][-1] if n != SIZES[kind][-1] else SIZES[kind][0]
    entry = _entry(kind, suffix, other, 1)
    if kind in RADIX_SIZES:
        args = {"fftLen": other, "ifftFlag": 1 - scalars["ifftFlag"], "bitReverseFlag": 1 - scalars["bitReverseFlag"]}
    elif kind == "rfft":
        args = {"fftLenReal": other, "ifftFlagR": 1 - scalars["ifftFlagR"],
                "bitReverseFlag": 1 - scalars["bitReverseFlag"]}
    elif kind == "mfcc":
        args = {"fftLen": other, **{k: v for k, v in scalars.items() if k != "fftLen"}, **arrays}
    else:
        args = {"fftLen": other}
    return Instance(init=entry, args=args)


def init(case):
    kind, suffix, n, generic = _parse(case)
    arrays, scalars = {}, {}
    if kind in RADIX_SIZES:
        ifft, bitrev = _flags(case)
        scalars = {"fftLen": n, "ifftFlag": ifft, "bitReverseFlag": bitrev}
        fields = FIELDS["radix_float" if suffix in FLOATS else "radix_fixed"]
    elif kind == "rfft":
        ifft, bitrev = _flags(case)
        scalars = {"ifftFlagR": ifft, "bitReverseFlag": bitrev}
        if generic:
            scalars["fftLenReal"] = n
        fields = FIELDS["rfft"]
    else:
        if "ifft" in case.values or "bitrev" in case.values:
            raise PackError(f"{case.name}: {case.entry} takes no direction or bit-reversal flag")
        if generic:
            scalars["fftLen"] = n
        fields = FIELDS[kind]
        if kind == "cfft" and suffix == "f32":
            fields = ("fftLen",)
    if kind == "mfcc":
        dtype = tm.DTYPES[suffix]
        nb_mel, nb_dct, positions, lengths, weights = tm.bank(n)
        scalars.update(nbMelFilters=nb_mel, nbDctOutputs=nb_dct)
        arrays = {"dctCoefs": tm._coefs(tm.dct(nb_dct, nb_mel), dtype), "filterPos": positions,
                  "filterLengths": lengths, "filterCoefs": tm._coefs(weights, dtype),
                  "windowCoefs": tm._coefs(tm.hann(n), dtype)}
    instance = _pre_init(kind, suffix, n, scalars, {k: v.copy() for k, v in arrays.items()})
    return CaseSpec(arrays=arrays, outputs={f"S.{f}": 1 for f in fields}, scalars=scalars,
                    instances={"S": instance})


def descriptors(contracts):
    functions = getattr(contracts, "functions", {}) or {}
    docs = []
    for kind, suffixes in SUFFIXES.items():
        for suffix in suffixes:
            for index, n in enumerate(SIZES[kind]):
                for generic in (1,) if kind in RADIX_SIZES else (0, 1):
                    entry = _entry(kind, suffix, n, generic)
                    if entry not in functions:
                        continue
                    params = {"kind": kind, "n": n, "generic": generic}
                    tag = "_generic" if generic and kind not in RADIX_SIZES else ""
                    if kind in RADIX_SIZES or kind == "rfft":
                        # Alternate the direction and bit-reversal flags across lengths.
                        params.update(ifft=index % 2, bitrev=(index // 2) % 2)
                        tag += f"_i{params['ifft']}_b{params['bitrev']}"
                    docs.append(bm._doc(f"init_{kind}_{suffix}_n{n}{tag}", entry, **params))
    return {f"{FAMILY}/inits.yaml": docs} if docs else {}


def register(pack):
    entries = sorted({_entry(kind, s, n, g) for kind, suffixes in SUFFIXES.items() for s in suffixes
                      for n in SIZES[kind] for g in ((1,) if kind in RADIX_SIZES else (0, 1))})
    pack.generator("transform_init.init", init, entries=entries)
    pack.descriptor_source(descriptors)
