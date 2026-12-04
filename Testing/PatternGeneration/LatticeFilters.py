"""Patterns for the FIR and IIR lattice filters in the LatticeFilters suite.

The floating-point references are the recurrences in float64. The Q15 and Q31 references model the
plain C fixed-point operations with Python integers, including truncation and saturation.

The float32 tolerances are running error bounds: the recurrences are evaluated on Rounded values, which
carry the rounding error of every float32 multiplication and addition to each output (first order).
The largest bound over all outputs must stay below the tolerance in LatticeFilters.cpp.
"""
import math
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Filtering', 'LatticeFilters')
SEED = 0x1A771CE
STAGES = (1, 2, 3, 4, 5, 8, 9)
BLOCKS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33)
FLOAT_REL_ERROR = {'Fir': 7.4e-7, 'Iir': 1.9e-5}  # FIR_FLOAT_REL_ERROR and IIR_FLOAT_REL_ERROR
UNIT_ROUNDOFF = 2.0 ** -24


def quantize(values, bits):
    scale = 1 << bits
    limit = scale - 1
    return [int(np.clip(np.rint(value * scale), -scale, limit)) for value in values]


def fixed_float(value, bits):
    return value / float(1 << bits)


def saturate(value, bits):
    limit = 1 << bits
    return min(limit - 1, max(-limit, value))


class Rounded:
    """A float64 value with the error each float32 operation behind it contributes, one array entry each."""
    operations = 0

    def __init__(self, value, errors):
        self.value = value
        self.errors = errors

    @classmethod
    def exact(cls, values, operations):
        cls.operations = 0
        return [cls(value, np.zeros(operations)) for value in values]

    @classmethod
    def round(cls, value, errors):
        errors[cls.operations] = UNIT_ROUNDOFF * abs(value)
        cls.operations += 1
        return cls(value, errors)

    def __add__(self, other):
        return self.round(self.value + other.value, self.errors + other.errors)

    def __sub__(self, other):
        return self.round(self.value - other.value, self.errors - other.errors)

    def __rmul__(self, constant):
        return self.round(constant * self.value, constant * self.errors)


def fir_float(samples, coeffs, zero=0.0):
    state = [zero] * len(coeffs)
    result = []
    for value in samples:
        previous = value
        for stage, coefficient in enumerate(coeffs):
            old = state[stage]
            following = value + coefficient * old
            state[stage] = previous
            previous = coefficient * value + old
            value = following
        result.append(value)
    return result


def iir_float(samples, coeffs, ladder, zero=0.0):
    """The terms of each output's ladder sum; the lattice state carries over every call."""
    state = [zero] * len(coeffs)
    result = []
    for value in samples:
        updated = []
        for coefficient, old in zip(coeffs, state):
            value = value - coefficient * old
            updated.append(coefficient * value + old)
        updated.append(value)
        result.append([weight * term for weight, term in zip(ladder, updated)])
        state = updated[1:]
    return result


def check_float_bound(path, samples, coeffs, ladder=None):
    operations = len(samples) * (5 * len(coeffs) + 1)
    inputs = Rounded.exact(samples, operations)
    zero = Rounded(0.0, np.zeros(operations))
    if ladder is None:
        outputs = [(y.value, np.abs(y.errors).sum()) for y in fir_float(inputs, coeffs, zero)]
    else:
        # -ffast-math may sum the ladder terms in any order: no partial sum exceeds the sum of magnitudes.
        outputs = [(sum(t.value for t in terms),
                    np.abs(sum(t.errors for t in terms)).sum()
                    + len(coeffs) * UNIT_ROUNDOFF * sum(abs(t.value) for t in terms))
                   for terms in iir_float(inputs, coeffs, ladder, zero)]
    bound = max(error / abs(value) for value, error in outputs) + UNIT_ROUNDOFF  # and the stored reference
    if bound > FLOAT_REL_ERROR[path]:
        raise ValueError(f"{path}: rounding bound {bound:.4g} exceeds the tolerance {FLOAT_REL_ERROR[path]}")
    return bound


def fir_fixed(samples, coeffs, bits):
    state = [0] * len(coeffs)
    result = []
    for sample in samples:
        value = sample
        previous = value
        for stage, coefficient in enumerate(coeffs):
            old = state[stage]
            if bits == 15:
                following = saturate(value + ((old * coefficient) >> 15), bits)
                updated = saturate(((value * coefficient) >> 15) + old, bits)
            else:
                following = value + (((old * coefficient) >> 32) << 1)
                updated = (((value * coefficient) >> 32) << 1) + old
                if not (-2**31 <= following < 2**31 and -2**31 <= updated < 2**31):
                    raise ValueError("Q31 FIR reference exceeds the documented 1.31 range")
            state[stage] = previous
            previous = updated
            value = following
        result.append(value)
    return result


def iir_fixed(samples, coeffs, ladder, bits):
    block = len(samples) // 3
    state = [0] * (len(coeffs) + block)
    result = []
    for call in range(3):
        for sample in range(block):
            position = call * block + sample
            value = samples[position]
            accumulator = 0
            for stage, coefficient in enumerate(coeffs):
                slot = sample + stage
                old = state[slot]
                following = saturate(value - ((old * coefficient) >> bits), bits)
                updated = saturate(((following * coefficient) >> bits) + old, bits)
                state[slot] = updated
                accumulator += updated * ladder[stage]
                value = following
            accumulator += value * ladder[-1]
            result.append(saturate(accumulator >> bits, bits) if bits == 15 else accumulator >> bits)
            state[sample + len(coeffs)] = value
        state[:len(coeffs)] = state[block:block + len(coeffs)]
    return result


def encode(name, values, kind, bits=None):
    marker = {'f32': 'W', 'q15': 'H', 'q31': 'W', 'u32': 'W'}[kind]
    lines = [marker, str(len(values))]
    for value in values:
        if kind == 'f32':
            number = np.float32(value)
            raw = struct.unpack('<I', struct.pack('<f', number))[0]
            lines.extend((f'// {float(number):.9g}', f'0x{raw:08X}'))
        elif kind == 'u32':
            lines.extend((f'// {value}', f'0x{value:08X}'))
        else:
            mask = (1 << (bits + 1)) - 1
            lines.extend((f'// {fixed_float(value, bits):.9g}',
                          f'0x{value & mask:0{(bits + 1) // 4}X}'))
    return '\n'.join(lines) + '\n'


def patterns():
    rng = np.random.default_rng(SEED)
    sign_rng = np.random.default_rng(SEED + 1)

    def signed(values):
        return [value * int(sign) for value, sign in zip(values, sign_rng.choice((-1, 1), len(values)))]

    cases = [(stages, block, False) for stages in STAGES for block in BLOCKS]
    cases.append((1, 1, True))
    configs = []
    offsets = {name: [] for name in ('f32', 'q15', 'q31')}
    inputs = {(name, path): [] for name in offsets for path in ('Fir', 'Iir')}
    refs = {(name, path): [] for name in offsets for path in ('Fir', 'Iir')}
    coefficient_sets = {name: [] for name in offsets}
    ladder_sets = {name: [] for name in offsets}

    for stages, block, saturation_case in cases:
        count = block * 3
        if saturation_case:
            reflection = [0.8]
            ladder = [0.8, 0.8]
        else:
            reflection = rng.uniform(0.12, 0.42, stages).tolist()
            ladder = rng.uniform(0.04, 0.15, stages + 1).tolist()

        for name, bits in (('f32', None), ('q15', 15), ('q31', 31)):
            co = len(coefficient_sets[name])
            vo = len(ladder_sets[name])
            if bits is None:
                coeff = np.asarray(reflection, dtype=np.float32).tolist()
                ladder_values = np.asarray(ladder, dtype=np.float32).tolist()
                coefficient_sets[name].extend(coeff)
                ladder_sets[name].extend(ladder_values)
                if saturation_case:
                    fir_values = iir_values = np.full(count, 0.8, dtype=np.float32).tolist()
                else:
                    fir_values = rng.uniform(0.015, 0.07, count).astype(np.float32).tolist()
                    iir_values = rng.uniform(0.015, 0.07, count).astype(np.float32).tolist()
                fir_result = fir_float(fir_values, coeff)
                iir_result = [math.fsum(terms) for terms in iir_float(iir_values, coeff, ladder_values)]
                check_float_bound('Fir', fir_values, coeff)
                check_float_bound('Iir', iir_values, coeff, ladder_values)
            else:
                coeff = quantize(reflection, bits)
                ladder_values = quantize(ladder, bits)
                if not saturation_case:
                    coeff, ladder_values = signed(coeff), signed(ladder_values)
                coefficient_sets[name].extend(coeff)
                ladder_sets[name].extend(ladder_values)
                if saturation_case and bits == 15:
                    fir_values = [2**15 - 1] * count
                    iir_values = [2**15 - 1] * count
                elif saturation_case and bits == 31:
                    fir_values = quantize([0.001] * count, bits)
                    iir_values = [2**31 - 1] * count
                    ladder_values = quantize([0.12, 0.12], bits)
                    ladder_sets[name][-2:] = ladder_values
                else:
                    amp = 0.035 if bits == 15 else 0.0015
                    fir_values = signed(quantize(rng.uniform(amp, amp * 2.0, count), bits))
                    iir_values = signed(quantize(rng.uniform(amp, amp * 2.0, count), bits))
                fir_result = fir_fixed(fir_values, coeff, bits)
                iir_result = iir_fixed(iir_values, coeff, ladder_values, bits)

            offsets[name].append((co, vo))
            inputs[(name, 'Fir')].extend(fir_values)
            inputs[(name, 'Iir')].extend(iir_values)
            refs[(name, 'Fir')].extend(fir_result)
            refs[(name, 'Iir')].extend(iir_result)

        configs.extend((stages, block, len(inputs[('f32', 'Fir')]) - count,
                        offsets['f32'][-1][0], offsets['f32'][-1][1],
                        len(refs[('f32', 'Fir')]) - count, int(saturation_case)))

    result = {'Configs1_u32.txt': encode('', configs, 'u32')}
    for name in offsets:
        kind = 'f32' if name == 'f32' else name
        result[f'Coefs1_{kind}.txt'] = encode('', coefficient_sets[name], kind, 15 if name == 'q15' else 31)
        result[f'Ladder1_{kind}.txt'] = encode('', ladder_sets[name], kind, 15 if name == 'q15' else 31)
        for path in ('Fir', 'Iir'):
            result[f'Inputs{path}1_{kind}.txt'] = encode('', inputs[(name, path)], kind,
                                                           15 if name == 'q15' else 31)
            result[f'Refs{path}1_{kind}.txt'] = encode('', refs[(name, path)], kind,
                                                        15 if name == 'q15' else 31)
    return result


def generate_patterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, text in patterns().items():
        with open(os.path.join(FOLDER, name), 'w', encoding='ascii', newline='\n') as pattern_file:
            pattern_file.write(text)


if __name__ == '__main__':
    generate_patterns()
