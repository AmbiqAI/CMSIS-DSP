# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generate references for the legacy radix-2 and radix-4 complex FFT tests.

Run from anywhere with ``python Testing/PatternGeneration/LegacyCFFT.py``.  Inputs are generated
with NumPy's fixed seed.  Floating-point references use NumPy's float64 FFT.  The integer models follow
the kernels' stage shifts and Q-format multiplies, including their truncation points, so fixed
references are exact.  The q15 kernels round differently with ARM_MATH_DSP, so q15 has a reference
set for each branch; ``dsp=True`` follows the SIMD instructions of that branch.
"""
import math
import os
import re
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "..", "Patterns", "DSP", "Transform", "LegacyCFFT")
RADIX2 = tuple(1 << power for power in range(4, 13))
RADIX4 = (16, 64, 256, 1024, 4096)
FORMATS = {
    "f32": ("W", 8),
    "f16": ("H", 4),
    "q15": ("H", 4),
    "q31": ("W", 8),
    "u32": ("W", 8),
}


def signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def table(name, bits):
    path = os.path.join(HERE, "..", "..", "Source", "CommonTables", "arm_common_tables.c")
    text = open(path, encoding="utf-8").read()
    match = re.search(rf"const q\d+_t {name}\[\d+\][^=]*=\s*\{{(.*?)\}};", text, re.S)
    if not match:
        raise ValueError(f"cannot find {name}")
    values = [signed(int(value, 16), bits) for value in re.findall(r"0x([0-9A-Fa-f]+)", match.group(1))]
    if len(values) != 6144:
        raise ValueError(f"unexpected coefficient count in {name}: {len(values)}")
    return values


TWIDDLE15 = table("twiddleCoef_4096_q15", 16)
TWIDDLE31 = table("twiddleCoef_4096_q31", 32)


def sat16(value):
    return max(-32768, min(32767, value))


def q15mul(a, b):
    return (a * b) >> 16


def half_add(a, b, dsp):
    """SHADD16 halves the sum; plain C halves each operand first."""
    return (a + b) >> 1 if dsp else (a >> 1) + (b >> 1)


def half_sub(a, b, dsp):
    return (a - b) >> 1 if dsp else (a >> 1) - (b >> 1)


def q31mul(a, b, rounded=False):
    product = a * b
    return (product + (1 << 31)) >> 32 if rounded else product >> 32


def q15_complex_mul(real, imag, index, stride, inverse):
    c, s = TWIDDLE15[2 * index * stride:2 * index * stride + 2]
    if inverse:
        s = -s
    return ((real * c + imag * s) >> 16, (-real * s + imag * c) >> 16)


def q31_complex_mul(real, imag, index, stride, inverse):
    c, s = TWIDDLE31[2 * index * stride:2 * index * stride + 2]
    if inverse:
        return (q31mul(real, c) - q31mul(imag, s),
                q31mul(imag, c) + q31mul(real, s))
    return (q31mul(real, c) + q31mul(imag, s),
            q31mul(imag, c) - q31mul(real, s))


def radix2_fixed(values, bits, inverse, dsp=False):
    out = list(values)
    length = len(out) // 2
    for span in (length >> shift for shift in range(length.bit_length())):
        if span < 2:
            break
        half = span // 2
        first = span == length
        last = span == 2
        for base in range(0, length, span):
            for j in range(half):
                a, b = base + j, base + j + half
                ar, ai, br, bi = out[2*a], out[2*a+1], out[2*b], out[2*b+1]
                if bits == 15:
                    if first:
                        ar0, ai0, br0, bi0 = ar >> 1, ai >> 1, br >> 1, bi >> 1
                        out[2*a] = ((ar0 + br0) >> 1)
                        out[2*a+1] = ((ai0 + bi0) >> 1)
                        dr, di = ar0 - br0, ai0 - bi0
                    elif last:
                        last_stage = (ar + br, ai + bi, ar - br, ai - bi)
                        if dsp:
                            last_stage = [sat16(x) for x in last_stage]
                        out[2*a:2*a+2], out[2*b:2*b+2] = last_stage[:2], last_stage[2:]
                        continue
                    else:
                        out[2*a], out[2*a+1] = (ar + br) >> 1, (ai + bi) >> 1
                        dr, di = ar - br, ai - bi
                    ci = j * (4096 // span)
                    if dsp:
                        # QSUB16, then SMUAD/SMUSDX or SMUSD/SMUADX: one truncation of the sum of products.
                        out[2*b:2*b+2] = q15_complex_mul(sat16(dr), sat16(di), ci, 1, inverse)
                        continue
                    c, s = TWIDDLE15[2*ci:2*ci+2]
                    if inverse:
                        out[2*b] = q15mul(dr, c) - q15mul(di, s)
                        out[2*b+1] = q15mul(di, c) + q15mul(dr, s)
                    else:
                        out[2*b] = q15mul(dr, c) + q15mul(di, s)
                        out[2*b+1] = q15mul(di, c) - q15mul(dr, s)
                else:
                    if first:
                        ar0, ai0, br0, bi0 = ar >> 1, ai >> 1, br >> 1, bi >> 1
                        out[2*a] = (ar0 + br0) >> 1
                        out[2*a+1] = (ai0 + bi0) >> 1
                        dr, di = ar0 - br0, ai0 - bi0
                    elif last:
                        out[2*a], out[2*a+1] = ar + br, ai + bi
                        out[2*b], out[2*b+1] = ar - br, ai - bi
                        continue
                    else:
                        out[2*a], out[2*a+1] = (ar + br) >> 1, (ai + bi) >> 1
                        dr, di = ar - br, ai - bi
                    ci = j * (4096 // span)
                    c, s = TWIDDLE31[2*ci:2*ci+2]
                    if inverse:
                        out[2*b] = q31mul(dr, c, True) - q31mul(di, s, True)
                        out[2*b+1] = q31mul(di, c, True) + q31mul(dr, s, True)
                    else:
                        out[2*b] = q31mul(dr, c, True) + q31mul(di, s, True)
                        out[2*b+1] = q31mul(di, c, True) - q31mul(dr, s, True)
    return out


def radix4_q15(values, inverse, dsp=False):
    out = list(values)
    length = len(out) // 2
    span = length
    first = True
    while span > 4:
        quarter = span // 4
        for base in range(0, length, span):
            for j in range(quarter):
                ids = [base+j+x*quarter for x in range(4)]
                v = [[out[2*i], out[2*i+1]] for i in ids]
                if first:
                    v = [[x >> 2 for x in z] for z in v]
                (xr, xi), (yr, yi), (zr, zi), (wr, wi) = v
                r0, r1 = sat16(xr+zr), sat16(xi+zi)
                s0, s1 = sat16(xr-zr), sat16(xi-zi)
                t0, t1 = sat16(yr+wr), sat16(yi+wi)
                u0, u1 = sat16(yr-wr), sat16(yi-wi)
                if first:
                    y0 = half_add(r0, t0, dsp), half_add(r1, t1, dsp)
                    a0, a1 = r0-t0, r1-t1
                    if inverse:
                        br, bi = s0-u1, s1+u0
                        cr, ci = s0+u1, s1-u0
                    else:
                        br, bi = s0+u1, s1-u0
                        cr, ci = s0-u1, s1+u0
                else:
                    y0 = half_add(r0, t0, dsp) >> 1, half_add(r1, t1, dsp) >> 1
                    a0, a1 = half_sub(r0, t0, dsp), half_sub(r1, t1, dsp)
                    if inverse:
                        br, bi = half_sub(s0, u1, dsp), half_add(s1, u0, dsp)
                        cr, ci = half_add(s0, u1, dsp), half_sub(s1, u0, dsp)
                    else:
                        br, bi = half_add(s0, u1, dsp), half_sub(s1, u0, dsp)
                        cr, ci = half_sub(s0, u1, dsp), half_add(s1, u0, dsp)
                step = 4096 // span
                y2 = q15_complex_mul(a0, a1, 2*j, step, inverse)
                y1 = q15_complex_mul(br, bi, j, step, inverse)
                y3 = q15_complex_mul(cr, ci, 3*j, step, inverse)
                for i, z in zip(ids, (y0, y2, y1, y3)):
                    out[2*i], out[2*i+1] = z
        span //= 4
        first = False

    for base in range(0, length, 4):
        x0, y0 = out[2*base], out[2*base+1]
        x1, y1 = out[2*(base+1)], out[2*(base+1)+1]
        x2, y2 = out[2*(base+2)], out[2*(base+2)+1]
        x3, y3 = out[2*(base+3)], out[2*(base+3)+1]
        r0, r1 = sat16(x0+x2), sat16(y0+y2)
        s0, s1 = sat16(x0-x2), sat16(y0-y2)
        t0, t1 = sat16(x1+x3), sat16(y1+y3)
        u0, u1 = sat16(x1-x3), sat16(y1-y3)
        z0 = half_add(r0, t0, dsp), half_add(r1, t1, dsp)
        z2 = half_sub(r0, t0, dsp), half_sub(r1, t1, dsp)
        if inverse:
            z1 = half_sub(s0, u1, dsp), half_add(s1, u0, dsp)
            z3 = half_add(s0, u1, dsp), half_sub(s1, u0, dsp)
        else:
            z1 = half_add(s0, u1, dsp), half_sub(s1, u0, dsp)
            z3 = half_sub(s0, u1, dsp), half_add(s1, u0, dsp)
        for i, z in zip((base, base+1, base+2, base+3), (z0, z2, z1, z3)):
            out[2*i], out[2*i+1] = z
    return out


def radix4_q31(values, inverse):
    out = list(values)
    length = len(out) // 2
    span = length
    first = True
    while span > 4:
        quarter = span // 4
        for base in range(0, length, span):
            for j in range(quarter):
                ids = [base+j+x*quarter for x in range(4)]
                v = [[out[2*i], out[2*i+1]] for i in ids]
                if first:
                    v = [[x >> 4 for x in z] for z in v]
                (xr, xi), (yr, yi), (zr, zi), (wr, wi) = v
                r0, r1, s0, s1 = xr+zr, xi+zi, xr-zr, xi-zi
                t0, t1, u0, u1 = yr+wr, yi+wi, yr-wr, yi-wi
                if first:
                    y0 = r0+t0, r1+t1
                    a0, a1 = r0-t0, r1-t1
                    if inverse:
                        br, bi = s0-u1, s1+u0
                        cr, ci = s0+u1, s1-u0
                    else:
                        br, bi = s0+u1, s1-u0
                        cr, ci = s0-u1, s1+u0
                else:
                    y0 = (r0+t0) >> 2, (r1+t1) >> 2
                    a0, a1 = r0-t0, r1-t1
                    if inverse:
                        br, bi = s0-u1, s1+u0
                        cr, ci = s0+u1, s1-u0
                    else:
                        br, bi = s0+u1, s1-u0
                        cr, ci = s0-u1, s1+u0
                step = 4096 // span
                y2 = q31_complex_mul(a0, a1, 2*j, step, inverse)
                y1 = q31_complex_mul(br, bi, j, step, inverse)
                y3 = q31_complex_mul(cr, ci, 3*j, step, inverse)
                if first:
                    y1 = (y1[0] << 1, y1[1] << 1)
                    y2 = (y2[0] << 1, y2[1] << 1)
                    y3 = (y3[0] << 1, y3[1] << 1)
                else:
                    y1 = (y1[0] >> 1, y1[1] >> 1)
                    y2 = (y2[0] >> 1, y2[1] >> 1)
                    y3 = (y3[0] >> 1, y3[1] >> 1)
                for i, z in zip(ids, (y0, y2, y1, y3)):
                    out[2*i], out[2*i+1] = z
        span //= 4
        first = False
    for base in range(0, length, 4):
        vals = [[out[2*(base+i)], out[2*(base+i)+1]] for i in range(4)]
        (xr, xi), (yr, yi), (zr, zi), (wr, wi) = vals
        z0 = xr+yr+zr+wr, xi+yi+zi+wi
        z2 = xr-yr+zr-wr, xi-yi+zi-wi
        z1 = (xr-zr)+(yi-wi), (xi-zi)-(yr-wr)
        z3 = (xr-zr)-(yi-wi), (xi-zi)+(yr-wr)
        if inverse:
            z1 = (xr-zr)-(yi-wi), (xi-zi)+(yr-wr)
            z3 = (xr-zr)+(yi-wi), (xi-zi)-(yr-wr)
        for i, z in zip((base, base+1, base+2, base+3), (z0, z2, z1, z3)):
            out[2*i], out[2*i+1] = z
    return out


def reverse_bits(index, width):
    result = 0
    for _ in range(width):
        result = (result << 1) | (index & 1)
        index >>= 1
    return result


def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def f16_bits(value):
    return int(np.asarray(np.float16(value)).view(np.uint16))


def render(kind, values, comments=None):
    letter, digits = FORMATS[kind]
    mask = (1 << (4 * digits)) - 1
    lines = [letter, str(len(values))]
    for i, value in enumerate(values):
        lines.append(f"// {comments[i] if comments is not None else value}")
        lines.append(f"0x{int(value) & mask:0{digits}X}")
    return "\n".join(lines) + "\n"


def float_input(rng, kind, sizes):
    values, offsets = [], {}
    for n in sizes:
        offsets[n] = len(values)
        samples = rng.uniform(-0.02, 0.02, (n, 2))
        dtype = np.float16 if kind == "f16" else np.float32
        samples = samples.astype(dtype)
        values.extend(samples.reshape(-1))
    if kind == "f16":
        return [f16_bits(x) for x in values], offsets
    return [f32_bits(x) for x in values], offsets


def fixed_input(rng, bits, sizes):
    scale = (1 << (bits-1))-1
    minimum = -(1 << (bits-1))
    edge = np.asarray([
        [scale, scale], [minimum, minimum], [scale, minimum], [minimum, scale],
        [scale-1, minimum+1], [minimum+1, scale-1], [scale, 0], [minimum, 0],
    ], dtype=np.int64)
    values, offsets = [], {}
    for n in sizes:
        offsets[n] = len(values)
        samples = np.rint(rng.uniform(-0.02, 0.02, (n, 2))*scale).astype(np.int64)
        samples[:len(edge)] = edge
        values.extend(int(x) for x in samples.reshape(-1))
    return values, offsets


def decode_inputs(values, kind):
    if kind == "f32":
        return [struct.unpack("<f", struct.pack("<I", x))[0] for x in values]
    if kind == "f16":
        return [float(np.asarray(x, dtype=np.uint16).view(np.float16)) for x in values]
    return values


def reference(values, kind, radix, n, inverse, bitreverse, dsp=False):
    if kind in ("f32", "f16"):
        samples = np.asarray(values, dtype=np.float64).reshape(n, 2)
        complex_input = samples[:, 0] + 1j*samples[:, 1]
        dtype = np.float16 if kind == "f16" else np.float32
        result = np.fft.ifft(complex_input) if inverse else np.fft.fft(complex_input)
        output = np.column_stack((result.real, result.imag)).astype(dtype).reshape(-1)
        if not bitreverse:
            width = int(math.log2(n))
            order = [reverse_bits(i, width) for i in range(n)]
            output = np.asarray(output).reshape(n,2)[order].reshape(-1)
        return output.tolist()
    source = list(values)
    output = (radix2_fixed(source, 15 if kind == "q15" else 31, inverse, dsp) if radix == 2 else
              radix4_q15(source, inverse, dsp) if kind == "q15" else radix4_q31(source, inverse))
    # The deprecated fixed-point radix-2 wrappers always call bit reversal, even
    # when their instance flag is zero; radix-4 honors the flag.
    if radix == 2 or bitreverse:
        order = [reverse_bits(i, int(math.log2(n))) for i in range(n)]
        output = [x for i in order for x in output[2*i:2*i+2]]
    return output


def patterns():
    rng = np.random.default_rng(0xCFF7)
    sizes = RADIX2
    configs = {2: [], 4: []}
    for radix, lengths in ((2, RADIX2), (4, RADIX4)):
        for n in lengths:
            configs[radix].extend((n, 0))

    files = {"SizesRadix2_u32.txt": render("u32", configs[2]),
             "SizesRadix4_u32.txt": render("u32", configs[4])}
    inputs = {}
    for kind in ("f32", "f16"):
        inputs[kind], offsets = float_input(rng, kind, sizes)
        files[f"Inputs1_{kind}.txt"] = render(kind, inputs[kind])
    for kind, bits in (("q15",16), ("q31",32)):
        inputs[kind], offsets = fixed_input(rng, bits, sizes)
        files[f"Inputs1_{kind}.txt"] = render(kind, inputs[kind])
    for radix, lengths in ((2,RADIX2),(4,RADIX4)):
        configs[radix] = [(n, offsets[n]) for n in lengths]
        files[f"SizesRadix{radix}_u32.txt"] = render("u32", [x for row in configs[radix] for x in row])

    for kind, dsp in (("f32",False),("f16",False),("q15",False),("q15",True),("q31",False)):
        raw = inputs[kind]
        decoded = decode_inputs(raw, kind)
        for radix,lengths in ((2,RADIX2),(4,RADIX4)):
            for inverse in (False,True):
                for bitreverse in (False,True):
                    encoded = []
                    for n in lengths:
                        offset=offsets[n]
                        source=decoded[offset:offset+2*n]
                        encoded.extend(reference(source,kind,radix,n,inverse,bitreverse,dsp))
                    if kind == "f32":
                        encoded = [f32_bits(value) for value in encoded]
                    elif kind == "f16":
                        encoded = [f16_bits(value) for value in encoded]
                    quarter = ("Inv" if inverse else "Fwd") + ("Rev" if bitreverse else "NoRev")
                    files[f"RefRadix{radix}{'Dsp' if dsp else ''}{quarter}_{kind}.txt"] = render(kind, encoded)
    for kind, bits, dsp in (("q15", 15, False), ("q15", 15, True), ("q31", 31, False)):
        offset = offsets[16]
        source = inputs[kind][offset:offset+32]
        contract = radix2_fixed(source, bits, False, dsp)
        files[f"ExpectedRadix2Flag0{'Dsp' if dsp else ''}_{kind}.txt"] = render(kind, contract)
    return files


def generate():
    os.makedirs(FOLDER, exist_ok=True)
    for name, contents in patterns().items():
        with open(os.path.join(FOLDER,name),"w",encoding="ascii",newline="\n") as out:
            out.write(contents)


if __name__ == "__main__":
    generate()
