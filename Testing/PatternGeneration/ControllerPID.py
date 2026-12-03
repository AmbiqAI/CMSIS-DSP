# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the ControllerPIDF32, ControllerPIDQ31 and ControllerPIDQ15 suites: arm_pid_init, arm_pid_reset
and the inline arm_pid of each type.

Run from anywhere: python Testing/PatternGeneration/ControllerPID.py

Gains holds (Kp, Ki, Kd) rows; InitRefs holds A0, A1, A2 and the state after arm_pid_init on each row with
resetStateFlag 0, then 1, from a state holding the first three inputs. A0 = Kp + Ki + Kd, A1 = -Kp - 2 Kd and
A2 = Kd: exact for float32 (small integers times powers of two), and for fixed point the exact sum saturated once,
A1 negated before saturating, the same with and without ARM_MATH_DSP. The rows 'A0 in range after Kp + Ki
saturates', 'A1 in range after 2 Kd saturates' and the last six give a different A0 or A1 when the partial sum
Kp + Ki or 2 Kd is saturated first, down to one LSB at the limits; 'all smallest', 'A1 = -smallest saturates' and
'Kp = Kd = smallest' give the A1 whose negation after saturating overflows.

A configuration row (op, gain row, input offset, n) calls arm_pid_init with resetStateFlag op (0 or 1) on the
gain row, or arm_pid_reset (op 2), then arm_pid on n inputs; the state carries from row to row. Refs holds the
state after the op and the n outputs of y[n] = A0 x[n] + A1 x[n-1] + A2 x[n-2] + y[n-1]: in float64 for
float32; for q31 summed in a 64-bit accumulator that wraps, shifted right by 31 and y[n-1] added, neither
saturating; for q15 summed exactly with y[n-1] << 15, shifted right by 15 and saturated. The fixed-point
segments use gains whose partial sums in arm_pid_init stay in range (checked), so they test arm_pid alone.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Controller')
SEED = 20261202
BITS = {'q31': 32, 'q15': 16}
KEEP, RESET_FLAG, RESET = 0, 1, 2


def sat(v, bits):
    return max(-(1 << (bits - 1)), min((1 << (bits - 1)) - 1, v))


def wrap(v, bits):
    return (v + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))


def derived(kind, kp, ki, kd):
    """(A0, A1, A2) of the documented formulas."""
    if kind == 'f32':
        assert all(float(np.float32(v)) == v for v in (kp + ki + kd, -kp - 2 * kd)), 'inexact float32 sum'
        return kp + ki + kd, -kp - 2 * kd, kd
    return sat(kp + ki + kd, BITS[kind]), sat(-kp - 2 * kd, BITS[kind]), kd


def step(kind, a, state, x, wraps):
    """(output, next state) of one call of arm_pid; wraps collects the q31 overflows that occur."""
    s0, s1, y = state
    exact = a[0] * x + a[1] * s0 + a[2] * s1
    if kind == 'f32':
        out = exact + y
    elif kind == 'q31':
        acc = wrap(wrap(a[0] * x + a[1] * s0, 64) + a[2] * s1, 64)
        conv = wrap(acc >> 31, 32)
        out = wrap(conv + y, 32)
        wraps.update(k for k, hit in (('acc', acc != exact), ('conv', conv != acc >> 31), ('y', out != conv + y)) if hit)
    else:
        out = sat((exact + (y << 15)) >> 15, 16)
    return out, (x, s0, out)


def gain_rows(kind, rng):
    """{name: (Kp, Ki, Kd)}: rows 0 to 2 for the sequences, the others for the init test."""
    if kind == 'f32':
        rows = {f'random {i}': tuple(float(v) * 2.0 ** (scale - 12) for v in rng.integers(-2048, 2048, 3))
                for i, scale in enumerate((0, 0, 0, -24, -8, 8, 24))}
        return dict(rows, zero=(0.0, 0.0, 0.0))
    one = 1 << (BITS[kind] - 1)
    f = lambda *v: tuple(int(round(k * one)) for k in v)
    rows = {f'random {i}': tuple(int(v) for v in rng.integers(-one // 4, one // 4, 3)) for i in range(6)}
    return dict(rows, **{
        'zero': (0, 0, 0), 'A0 saturates high': f(0.6, 0.6, 0.1), 'A0 saturates low': f(-0.6, -0.6, -0.1),
        'A1 = largest value': (1, 0, -one // 2), 'all largest': (one - 1,) * 3, 'all smallest': (-one,) * 3,
        'A0 in range after Kp + Ki saturates': f(0.75, 0.75, -0.75), 'A1 in range after 2 Kd saturates': f(-0.9, 0, 0.75),
        'A1 = -smallest saturates': (0, 0, -one // 2), 'saturating output': f(0.5, 0.25, 0), 'A0 = -1': (-1, 0, 0),
        'accumulator wraps': f(-0.01, -0.49, -0.49),
        # Saturating the partial sums (Kp + Ki, or 2 Kd) before adding the last gain gives a different value.
        'A0 in range after Kp + Ki saturates low': f(-0.75, -0.75, 0.75),
        'A0 = largest, Kp + Ki one above it': (one - 1, 1, -1), 'A0 = smallest, Kp + Ki one below it': (-one, -1, 1),
        'A1 = smallest, 2 Kd one above the largest': (-1, 0, one // 2), 'Kp = Kd = smallest': (-one, 0, -one),
        'Kp = Kd = smallest, Ki largest': (-one, one - 1, -one)})


def segments(kind, rows, rng):
    """[(op, gain row name, inputs)] of the sequence test."""
    if kind == 'f32':
        rand = lambda n: [float(v) for v in rng.standard_normal(n).astype(np.float32)]
        scale = lambda v: v
    else:
        one = 1 << (BITS[kind] - 1)
        rand = lambda n: [int(v) for v in rng.integers(-one, one, n)]
        scale = lambda v: int(round(v * one))
    plan = [(RESET_FLAG, 'random 0', [scale(0.75)] * 16),                       # step response from zero
            (KEEP, 'random 1', [scale(k / 16 - 0.5) for k in range(16)]),      # ramp; the state carries over
            (RESET, 'random 1', rand(24)),                                     # arm_pid_reset keeps the gains
            (KEEP, 'random 2', rand(1)), (RESET_FLAG, 'random 0', []), (KEEP, 'random 1', rand(16)),
            (RESET_FLAG, 'zero', rand(4))]
    if kind == 'q15':
        plan += [(RESET_FLAG, 'saturating output', [one - 1] * 12),  # up to 0x7FFF and held there
                 (KEEP, 'saturating output', [-one] * 16),          # down to -0x8000 and held there
                 (RESET_FLAG, 'A0 = -1', [1 - one, -1, 1 - one])]   # -1 times -0x7FFF: the sum ends in 0x7FFF
    if kind == 'q31':
        plan += [(RESET_FLAG, 'accumulator wraps', [int(v) for v in rng.choice([one - 1, -one, one // 2, -one // 2], 24)])]
    for _, name, _ in plan:
        kp, ki, kd = rows[name]
        assert kind == 'f32' or all(sat(v, BITS[kind]) == v for v in (kp + ki, ki + kd, kp + kd, kp + ki + kd, 2 * kd,
                                                                         kp + 2 * kd, -kp - 2 * kd, -2 * kd, -kp)), name
    return plan


def render(kind, values, comments=None):
    if kind == 'f32':
        words = [int(np.float32(v).view(np.uint32)) for v in values]
        comments = comments or [repr(float(np.float32(v))) for v in values]
    else:
        words = [v % (1 << (16 if kind == 'q15' else 32)) for v in values]
    letter, digits = ('H', 4) if kind == 'q15' else ('W', 8)
    lines = [letter, str(len(values))]
    for word, comment in zip(words, comments or values):
        lines += [f'// {comment}', f'0x{word:0{digits}X}']
    return '\n'.join(lines) + '\n'


def patterns(kind, rng):
    rows = gain_rows(kind, rng)
    names = list(rows)
    configs, inputs, refs, init_refs = [], [], [], []
    state, a, wraps = (0, 0, 0), None, set()
    for op, name, xs in segments(kind, rows, rng):
        if op != RESET:
            a = derived(kind, *rows[name])
        state = state if op == KEEP else (0, 0, 0)
        configs += [op, names.index(name), len(inputs), len(xs)]
        refs += list(state)
        for x in xs:
            out, state = step(kind, a, state, x, wraps)
            refs.append(out)
        inputs += xs
    assert kind != 'q31' or wraps == {'acc', 'conv', 'y'}, wraps
    for gains in rows.values():
        init_refs += list(derived(kind, *gains)) + inputs[:3] + list(derived(kind, *gains)) + [0, 0, 0]
    labels = ('op', 'gain row', 'input offset', 'n')
    return {f'Gains1_{kind}.txt': render(kind, [g for gains in rows.values() for g in gains],
                                         [f'{name}: {k} {g}' for name, gains in rows.items()
                                          for k, g in zip(('Kp', 'Ki', 'Kd'), gains)]),
            f'InitRefs1_{kind}.txt': render(kind, init_refs),
            f'Inputs1_{kind}.txt': render(kind, inputs),
            'Configs1_u32.txt': render('u32', configs, [f'{labels[i % 4]} {v}' for i, v in enumerate(configs)]),
            f'Refs1_{kind}.txt': render(kind, refs)}


def generatePatterns():
    rng = np.random.default_rng(SEED)
    for kind in ('f32', 'q31', 'q15'):
        folder = os.path.join(FOLDER, f'ControllerPID{kind.upper()}')
        os.makedirs(folder, exist_ok=True)
        for name, text in patterns(kind, rng).items():
            with open(os.path.join(folder, name), 'w') as out:
                out.write(text)


if __name__ == '__main__':
    generatePatterns()
