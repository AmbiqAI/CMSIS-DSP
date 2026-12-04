# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns of the ControllerClarkeParkF32 and ControllerClarkeParkQ31 suites: arm_clarke, arm_inv_clarke,
arm_park and arm_inv_park of Include/dsp/controller_functions.h, and the round trips Clarke then inverse Clarke
and Park then inverse Park. sin and cos are inputs, never computed by arm_sin_cos_*. Run from anywhere.

float32: the reference is the float64 transform and each output has a bound, computed exactly (fractions, or
60-digit decimals for sqrt(3)) and rounded up to float64. An output is t1 + t2, two float32 products: with the
products and the sum rounded (one product not under FMA contraction), |fl(s) - s| <= g2 (|t1| + |t2|),
g2 = 2u / (1 - 2u), u = 2^-24, plus the distance of s from the reference (for Clarke the header's float32
constants against 1/sqrt(3), 2/sqrt(3) and sqrt(3)/2). A round trip adds the first stage's bound carried
through the second and the distance of the exact composition from the identity. The bound is 0 for the
pass-through outputs and for a round trip whose every product and sum is a float32.

q31: the reference is the model of Regression/run_clarke_park_q31_saturation.py, which is imported, not copied:
each 64-bit product shifted right (floor) and kept in 64 bits, the two products of an output added or subtracted
in 64 bits and the result saturated once to q31, bit for bit on every variant. The inputs sit at and next to
0x7FFFFFFF and 0x80000000, where each product leaves the q31 range and each sum saturates, and where a product
leaves the range and the sum does not (the model's CANCELLATION cases); the generator checks that every one of
those events occurs, and that Clarke, Park and inverse Park each have cases whose outputs both the upstream
header, which narrowed a product with a wrapping cast, and saturating each product before the sum get wrong,
the latter on every CANCELLATION case. A round trip is compared with its input within a bound derived from
the floors (each loses less than one LSB), 0 where no product drops a bit.
"""
import math
import os
import sys
from decimal import Decimal, getcontext
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_clarke_park_q31_saturation as model  # noqa: E402

FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Controller')
SEED = 3003
getcontext().prec = 60
SQRT3 = F(Decimal(3).sqrt())
# The 60-digit sqrt(3) is within 1e-58 of the true one: a margin on every bound that uses it.
SQRT3_MARGIN = F(1, 10**50)
G2 = F(2, 2**24) / (1 - F(2, 2**24))
INT_MIN, INT_MAX = -2**31, 2**31 - 1


def literal_f32(text):
    """The float32 nearest the decimal literal, as the C compiler rounds `<text>f`."""
    x = np.float32(float(text))
    near = [np.nextafter(x, np.float32(-np.inf)), x, np.nextafter(x, np.float32(np.inf))]
    return float(min(near, key=lambda c: abs(F(float(c)) - F(text))))


C1, C2, C3 = literal_f32('0.57735026919'), literal_f32('1.15470053838'), literal_f32('0.8660254039')


def is_f32(q):
    return F(float(np.float32(float(q)))) == q


def up(q):
    """The smallest float64 >= q."""
    d = float(q)
    return math.nextafter(d, math.inf) if F(d) < q else d


# float32 ------------------------------------------------------------------------------------------------------


def f32_pairs(rng):
    edges = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, -1), (0.5, -0.25), (1e30, -1e30),
             (1e-20, 3e-20), (-2.5e-10, 1e10), (3.0, 2.0), (-1.5, 0.75), (2**-60, -(2**-60)), (1e20, 1e-20)]
    scale = 2.0 ** rng.integers(-40, 41, size=(48, 2))
    rand = (rng.uniform(-1, 1, size=(48, 2)) * scale).tolist()
    return [tuple(float(np.float32(v)) for v in p) for p in edges + rand]


def f32_quads(rng, pairs):
    exact = {0: (0.0, 1.0), 90: (1.0, 0.0), 180: (0.0, -1.0), 270: (-1.0, 0.0)}
    out = []
    for k, deg in enumerate(range(0, 360, 15)):
        s, c = exact.get(deg, (np.sin(np.radians(deg)), np.cos(np.radians(deg))))
        out.append(pairs[k % len(pairs)] + (s, c))
    for k, theta in enumerate(rng.uniform(-np.pi, np.pi, size=40)):
        out.append(pairs[(24 + k) % len(pairs)] + (np.sin(theta), np.cos(theta)))
    return [tuple(float(np.float32(v)) for v in q) for q in out]


def two_terms(t1, t2, true, ref):
    """Bound of the float32 two-term sum t1 + t2 (exact products) against the float64 reference."""
    return G2 * (abs(t1) + abs(t2)) + abs(t1 + t2 - true) + abs(F(ref) - true)


def f32_forward(pairs, quads):
    """{name: (refs, bounds)} of the four transforms; two outputs per case, in the order of the header."""
    s3 = F(1) / SQRT3
    out = {k: ([], []) for k in ('Clarke', 'InvClarke', 'Park', 'InvPark')}

    def add(name, values, bounds):
        out[name][0].extend(values)
        out[name][1].extend(bounds)

    for a, b in pairs:
        A, B = F(a), F(b)
        margin = SQRT3_MARGIN * (abs(A) + abs(B))
        beta = np.float64(a) / np.sqrt(3) + 2 * np.float64(b) / np.sqrt(3)
        add('Clarke', [a, beta], [0.0, up(two_terms(F(C1) * A, F(C2) * B, (A + 2 * B) * s3, beta) + margin)])
        ib = -0.5 * np.float64(a) + np.sqrt(3) / 2 * np.float64(b)
        add('InvClarke', [a, ib],
            [0.0, up(two_terms(-A / 2, F(C3) * B, -A / 2 + SQRT3 / 2 * B, ib) + margin)])
    for a, b, s, c in quads:
        A, B, S, C = map(F, (a, b, s, c))
        d, q = a * c + b * s, -a * s + b * c
        add('Park', [d, q], [up(two_terms(A * C, B * S, A * C + B * S, d)),
                             up(two_terms(-A * S, B * C, -A * S + B * C, q))])
        x, y = a * c - b * s, a * s + b * c
        add('InvPark', [x, y], [up(two_terms(A * C, -B * S, A * C - B * S, x)),
                                up(two_terms(A * S, B * C, A * S + B * C, y))])
    return out


def f32_round_trips(pairs, quads):
    """Bounds of (Clarke then inverse Clarke) and (Park then inverse Park) against their inputs."""
    clarke, park = [], []
    for a, b in pairs:
        A, B = F(a), F(b)
        beta = F(C1) * A + F(C2) * B
        e = G2 * (abs(F(C1) * A) + abs(F(C2) * B))
        ib = -A / 2 + F(C3) * beta
        exact = all(is_f32(v) for v in (F(C1) * A, F(C2) * B, beta, F(C3) * beta, ib)) and ib == B
        clarke += [0.0, 0.0 if exact else up(F(C3) * e + G2 * (abs(A) / 2 + F(C3) * (abs(beta) + e)) + abs(ib - B))]
    for a, b, s, c in quads:
        A, B, S, C = map(F, (a, b, s, c))
        d, q = A * C + B * S, -A * S + B * C
        e1, e2 = G2 * (abs(A * C) + abs(B * S)), G2 * (abs(A * S) + abs(B * C))
        x, y = d * C - q * S, d * S + q * C
        steps = (A * C, B * S, A * S, B * C, d, q, d * C, q * S, d * S, q * C, x, y)
        if all(is_f32(v) for v in steps) and (x, y) == (A, B):
            park += [0.0, 0.0]
            continue
        n = abs(S * S + C * C - 1)
        park += [up(abs(A) * n + abs(C) * e1 + abs(S) * e2 + G2 * (abs(C) * (abs(d) + e1) + abs(S) * (abs(q) + e2))),
                 up(abs(B) * n + abs(S) * e1 + abs(C) * e2 + G2 * (abs(S) * (abs(d) + e1) + abs(C) * (abs(q) + e2)))]
    return clarke, park


# q31 ----------------------------------------------------------------------------------------------------------

EVENTS = set()


def note(event):
    EVENTS.add(event)


def clarke(ia, ib):
    return model.clarke(ia, ib, note=note)


def inv_clarke(al, be):
    return model.inv_clarke(al, be, note=note)


def park(ia, ib, s, c):
    return model.park(ia, ib, s, c, note=note)


def inv_park(d, q, s, c):
    return model.inv_park(d, q, s, c, note=note)


# Each product but clarke p1 and inv_clarke p1 and p2 (whose constants are below 2^30, 2^31 and 2^31) can leave
# the q31 range.
REACHABLE = {'clarke p2 overflows', 'clarke sum saturates', 'inv_clarke sum saturates'} | {
    f'{n} {e}' for n in ('park', 'inv_park') for e in ('p1 overflows', 'p2 overflows', 'p3 overflows',
                                                       'p4 overflows', 'first saturates', 'second saturates')}


def first(pred, lo, hi):
    """The smallest x in [lo, hi] with pred(x), pred monotone and true at hi."""
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if pred(mid) else (mid + 1, hi)
    return lo


def saturates(fn, tag, *args):
    """Whether the model's 64-bit sum named tag leaves the q31 range (not merely equals a bound)."""
    notes = []
    fn(*args, note=notes.append)
    return f'{tag} saturates' in notes


def near(x):
    return [v for v in (x - 1, x, x + 1) if INT_MIN <= v <= INT_MAX]


def q31_pairs(rng):
    overflows = first(lambda b: (b * 0x49E69D16) >> 30 > INT_MAX, 0, INT_MAX)
    edges = sorted({INT_MIN, INT_MIN + 1, -2**30, -1, 0, 1, 2**30, INT_MAX - 1, INT_MAX, *near(overflows),
                    *near(-overflows)})
    pairs = [(a, b) for a in edges for b in edges] + [model.CANCELLATION[0][:2]]
    # Where the sums start to saturate, with the other input at an edge.
    pairs += [(INT_MAX, b) for b in near(first(lambda b: saturates(model.clarke, 'clarke sum', INT_MAX, b), 0, overflows - 1))]
    pairs += [(INT_MIN, b) for b in near(first(lambda b: not saturates(model.clarke, 'clarke sum', INT_MIN, b), -overflows + 1, 0))]
    pairs += [(a, INT_MAX) for a in near(first(lambda a: not saturates(model.inv_clarke, 'inv_clarke sum', a, INT_MAX), INT_MIN, 0))]
    pairs += [(a, INT_MIN) for a in near(first(lambda a: saturates(model.inv_clarke, 'inv_clarke sum', a, INT_MIN), 0, INT_MAX))]
    return pairs + [tuple(int(v) for v in p) for p in rng.integers(INT_MIN, INT_MAX, size=(64, 2), endpoint=True)]


def angle_q31(theta):
    return [max(INT_MIN, min(INT_MAX, round(f(theta) * 2**31))) for f in (math.sin, math.cos)]


def q31_quads(rng):
    values = [INT_MAX, INT_MIN, 0, 2**30, -1]
    trig = [INT_MAX, INT_MIN, 0, 0x5A82799A, -0x5A82799A]
    quads = [(a, b, s, c) for a in values for b in values for s in trig for c in trig] + list(model.CANCELLATION[1:])
    quads += [(INT_MAX, INT_MAX, s, INT_MAX) for s in near(first(lambda s: saturates(model.park, 'park first', INT_MAX, INT_MAX, s,
                                                                             INT_MAX), 0, INT_MAX))]
    quads += [(INT_MAX, INT_MAX, s, INT_MAX) for s in near(first(lambda s: not saturates(model.park, 'park second', INT_MAX, INT_MAX, s,
                                                                                 INT_MAX), INT_MIN, 0))]
    quads += [tuple(int(v) for v in q) for q in rng.integers(INT_MIN, INT_MAX, size=(32, 4), endpoint=True)]
    for theta in rng.uniform(-math.pi, math.pi, size=32):
        quads.append(tuple(int(v) for v in rng.integers(INT_MIN, INT_MAX, size=2, endpoint=True)) +
                     tuple(angle_q31(theta)))
    return quads


def q31_round_pairs(rng):
    edges = [(0, 0), (2**29, 0), (0, 2**29), (-2**29, 2**29), (2**29, -2**29), (1, -1)]
    return edges + [tuple(int(v) for v in p) for p in rng.integers(-2**29, 2**29, size=(48, 2), endpoint=True)]


def q31_round_quads(rng):
    quads = [(a, b, 0, INT_MIN) for a, b in ((2**30, -2**30), (1, -1), (INT_MAX, INT_MIN + 1), (0, 0))]
    quads += [(a, b, INT_MIN, 0) for a, b in ((2**30, -2**30), (1, -1), (INT_MAX, INT_MIN + 1), (0, 0))]
    quads += [(a, b, 0, INT_MAX) for a, b in ((2**30, -2**30), (12345, 0))]
    for theta in list(np.radians(range(0, 360, 30))) + list(rng.uniform(-math.pi, math.pi, size=36)):
        quads.append(tuple(int(v) for v in rng.integers(-2**30, 2**30, size=2, endpoint=True)) +
                     tuple(angle_q31(theta)))
    return quads


def differs(pairs, quads, narrow):
    """The transforms with a case whose output narrowing each product (model.wrap: the upstream header;
    model.clip: saturating each product) changes."""
    out = set()
    for name, f, cases in (('Clarke', model.clarke, pairs), ('InvClarke', model.inv_clarke, pairs),
                           ('Park', model.park, quads), ('InvPark', model.inv_park, quads)):
        if any(f(*c) != f(*c, narrow=narrow) for c in cases):
            out.add(name)
    return out


def exact_trip(products, sums):
    """No product drops a bit or leaves the q31 range, and no sum saturates."""
    return all((a * b) % 2**k == 0 and INT_MIN <= (a * b) >> k <= INT_MAX for a, b, k in products) and \
        all(INT_MIN <= v <= INT_MAX for v in sums)


def q31_trips(pairs, quads):
    """(Clarke round-trip outputs, bounds), (Park round-trip outputs, bounds); the bound is 0 when exact."""
    A, B, C = 0x24F34E8B, 0x49E69D16, 0x6ED9EBA1
    clarke_rt, park_rt = ([], []), ([], [])
    for ia, ib in pairs:
        al, be = clarke(ia, ib)
        ra, rb = inv_clarke(al, be)
        p1, p2 = (ia * A) >> 30, (ib * B) >> 30
        exact = exact_trip([(ia, A, 30), (ib, B, 30), (be, C, 31), (al, 2**30, 31)], [p1 + p2]) and rb == ib
        # |rb - ib| < |ia (AC/2^61 - 1/2) + ib (BC/2^61 - 1)| + 2C/2^31 + 1, and rb - ib is an integer.
        bound = abs(ia * (F(A * C, 2**61) - F(1, 2)) + ib * (F(B * C, 2**61) - 1)) + F(2 * C, 2**31) + 1
        clarke_rt[0].extend((ra, rb))
        clarke_rt[1].extend((0, 0 if exact else math.ceil(bound) - 1))
    for ia, ib, s, c in quads:
        d, q = park(ia, ib, s, c)
        ra, rb = inv_park(d, q, s, c)
        exact = exact_trip([(ia, c, 31), (ib, s, 31), (ia, s, 31), (ib, c, 31), (d, c, 31), (q, s, 31),
                            (d, s, 31), (q, c, 31)],
                           [((ia * c) >> 31) + ((ib * s) >> 31), ((ib * c) >> 31) - ((ia * s) >> 31),
                            ((d * c) >> 31) - ((q * s) >> 31), ((q * c) >> 31) + ((d * s) >> 31)]) and \
            (ra, rb) == (ia, ib)
        n = F(abs(s * s + c * c - 2**62), 2**62)
        # The first output of each stage loses [0, 2) LSB to its floors and the second (-1, 1) or [0, 2).
        ba = abs(ia) * n + F(2 * abs(c) + abs(s), 2**31) + 1
        bb = abs(ib) * n + F(abs(c) + 2 * abs(s), 2**31) + 2
        park_rt[0].extend((ra, rb))
        park_rt[1].extend((0, 0) if exact else (math.ceil(ba) - 1, math.ceil(bb) - 1))
    for (outs, bounds), inputs in ((clarke_rt, pairs), (park_rt, quads)):
        flat = [v for case in inputs for v in case[:2]]
        assert all(abs(o - x) <= e for o, x, e in zip(outs, flat, bounds))
        assert any(e == 0 and o == x for o, x, e in zip(outs[1::2], flat[1::2], bounds[1::2]))
    return clarke_rt[1], park_rt[1]


# patterns -----------------------------------------------------------------------------------------------------


def words(values, kind):
    """Pattern text: 'f32' and 'f64' values, or 32-bit integers ('q31' signed, 'u32' unsigned)."""
    if kind == 'f64':
        body = ''.join('// %r\n0x%016x\n' % (float(v), np.float64(v).view(np.uint64)) for v in values)
        return 'D\n%d\n' % len(values) + body
    if kind == 'f32':
        body = ''.join('// %r\n0x%08X\n' % (float(v), np.float32(v).view(np.uint32)) for v in values)
    else:
        assert all((INT_MIN if kind == 'q31' else 0) <= v <= (INT_MAX if kind == 'q31' else 2**32 - 1)
                   for v in values)
        body = ''.join('// %d\n0x%08X\n' % (v, v % 2**32) for v in values)
    return 'W\n%d\n' % len(values) + body


def patterns():
    """{suite folder: {file name: text}}."""
    rng = np.random.default_rng(SEED)
    pairs = f32_pairs(rng)
    quads = f32_quads(rng, pairs)
    forward = f32_forward(pairs, quads)
    trips = f32_round_trips(pairs, quads)
    f32 = {'Pairs1_f32.txt': words([v for p in pairs for v in p], 'f32'),
           'Quads1_f32.txt': words([v for q in quads for v in q], 'f32'),
           'ClarkeRoundBounds1_f64.txt': words(trips[0], 'f64'),
           'ParkRoundBounds1_f64.txt': words(trips[1], 'f64')}
    for name, (refs, bounds) in forward.items():
        f32[f'{name}Refs1_f64.txt'] = words(refs, 'f64')
        f32[f'{name}Bounds1_f64.txt'] = words(bounds, 'f64')

    pairs, quads = q31_pairs(rng), q31_quads(rng)
    EVENTS.clear()
    refs = {'Clarke': [v for p in pairs for v in clarke(*p)], 'InvClarke': [v for p in pairs for v in inv_clarke(*p)],
            'Park': [v for q in quads for v in park(*q)], 'InvPark': [v for q in quads for v in inv_park(*q)]}
    assert EVENTS == REACHABLE, sorted(REACHABLE ^ EVENTS)
    for narrow in (model.wrap, model.clip):
        changed = differs(pairs, quads, narrow)
        assert changed == {'Clarke', 'Park', 'InvPark'}, (narrow.__name__, changed)
    cancel = model.CANCELLATION
    assert cancel[0][:2] in pairs and all(c in quads for c in cancel[1:])
    assert model.clarke(*cancel[0][:2]) != model.clarke(*cancel[0][:2], narrow=model.clip)
    assert all(model.park(*c) != model.park(*c, narrow=model.clip) for c in cancel[1:3])
    assert all(model.inv_park(*c) != model.inv_park(*c, narrow=model.clip) for c in cancel[3:])
    round_pairs, round_quads = q31_round_pairs(rng), q31_round_quads(rng)
    EVENTS.clear()
    clarke_bounds, park_bounds = q31_trips(round_pairs, round_quads)
    assert not EVENTS, EVENTS  # the round-trip bounds assume that nothing overflows or saturates
    q31 = {'Pairs1_q31.txt': words([v for p in pairs for v in p], 'q31'),
           'Quads1_q31.txt': words([v for q in quads for v in q], 'q31'),
           'RoundPairs1_q31.txt': words([v for p in round_pairs for v in p], 'q31'),
           'RoundQuads1_q31.txt': words([v for q in round_quads for v in q], 'q31'),
           'ClarkeRoundBounds1_u32.txt': words(clarke_bounds, 'u32'),
           'ParkRoundBounds1_u32.txt': words(park_bounds, 'u32')}
    for name, values in refs.items():
        q31[f'{name}Refs1_q31.txt'] = words(values, 'q31')
    return {'ControllerClarkeParkF32': f32, 'ControllerClarkeParkQ31': q31}


def generatePatterns():
    for folder, files in patterns().items():
        os.makedirs(os.path.join(FOLDER, folder), exist_ok=True)
        for name, text in files.items():
            with open(os.path.join(FOLDER, folder, name), 'w') as f:
                f.write(text)


if __name__ == '__main__':
    generatePatterns()
