"""Patterns for the FIR and IIR lattice filters in the LatticeFilters suite.

The floating-point references use NumPy float64 recurrence arithmetic. The Q15 and Q31 references
model the plain C fixed-point operations with Python integers, including truncation and saturation.
"""
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, '..', 'Patterns', 'DSP', 'Filtering', 'LatticeFilters')
SEED = 0x1A771CE
STAGES = (1, 2, 3, 4, 5, 8, 9)
BLOCKS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33)


def quantize(values, bits):
    scale = 1 << bits
    limit = scale - 1
    return [int(np.clip(np.rint(value * scale), -scale, limit)) for value in values]


def fixed_float(value, bits):
    return value / float(1 << bits)


def saturate(value, bits):
    limit = 1 << bits
    return min(limit - 1, max(-limit, value))


def fir_float(samples, coeffs):
    state = np.zeros(len(coeffs), dtype=np.float64)
    result = []
    for sample in samples:
        value = np.float64(sample)
        previous = value
        for stage, coefficient in enumerate(coeffs):
            old = state[stage]
            following = value + np.float64(coefficient) * old
            state[stage] = previous
            previous = np.float64(coefficient) * value + old
            value = following
        result.append(value)
    return result


def iir_float(samples, coeffs, ladder):
    block = len(samples) // 3
    state = np.zeros(len(coeffs) + block, dtype=np.float64)
    result = []
    for call in range(3):
        for sample in range(block):
            position = call * block + sample
            value = np.float64(samples[position])
            accumulator = np.float64(0.0)
            for stage, coefficient in enumerate(coeffs):
                slot = sample + stage
                old = state[slot]
                following = value - np.float64(coefficient) * old
                updated = np.float64(coefficient) * following + old
                state[slot] = updated
                accumulator = accumulator + updated * np.float64(ladder[stage])
                value = following
            result.append(accumulator + value * np.float64(ladder[-1]))
            state[sample + len(coeffs)] = value
        state[:len(coeffs)] = state[block:block + len(coeffs)]
    return result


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
            mask = (1 << bits) - 1
            lines.extend((f'// {fixed_float(value, bits):.9g}',
                          f'0x{value & mask:0{(bits + 1) // 4}X}'))
    return '\n'.join(lines) + '\n'


def patterns():
    rng = np.random.default_rng(SEED)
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
                coeff = np.asarray(reflection, dtype=np.float32).astype(np.float64)
                ladder_values = np.asarray(ladder, dtype=np.float32).astype(np.float64)
                coefficient_sets[name].extend(coeff.tolist())
                ladder_sets[name].extend(ladder_values.tolist())
                if saturation_case:
                    fir_values = np.full(count, 0.8, dtype=np.float32).astype(np.float64)
                    iir_values = fir_values.copy()
                else:
                    fir_values = rng.uniform(0.015, 0.07, count).astype(np.float32).astype(np.float64)
                    iir_values = rng.uniform(0.015, 0.07, count).astype(np.float32).astype(np.float64)
                fir_result = fir_float(fir_values, coeff)
                iir_result = iir_float(iir_values, coeff, ladder_values)
            else:
                coeff = quantize(reflection, bits)
                ladder_values = quantize(ladder, bits)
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
                    fir_values = quantize(rng.uniform(amp, amp * 2.0, count), bits)
                    iir_values = quantize(rng.uniform(amp, amp * 2.0, count), bits)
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
