# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generate references for the legacy radix-2 and radix-4 complex FFT tests.

Run from anywhere with ``python Testing/PatternGeneration/LegacyCFFT.py``.  Inputs are generated
with NumPy's fixed seed.  Floating-point references use NumPy's float64 FFT; float16 references
round each scalar operation to binary16 without fused multiply-add.  The integer models follow
the plain-C stage shifts and Q-format multiplies, including their truncation points, so fixed
references are exact on the scalar and DSP implementations.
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


def radix2_fixed(values, bits, inverse):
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
                        out[2*a], out[2*a+1] = ar + br, ai + bi
                        out[2*b], out[2*b+1] = ar - br, ai - bi
                        continue
                    else:
                        out[2*a], out[2*a+1] = (ar + br) >> 1, (ai + bi) >> 1
                        dr, di = ar - br, ai - bi
                    ci = j * (4096 // span)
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


def radix4_q15(values, inverse):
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
                    y0 = (r0 >> 1)+(t0 >> 1), (r1 >> 1)+(t1 >> 1)
                    a0, a1 = r0-t0, r1-t1
                    if inverse:
                        br, bi = s0-u1, s1+u0
                        cr, ci = s0+u1, s1-u0
                    else:
                        br, bi = s0+u1, s1-u0
                        cr, ci = s0-u1, s1+u0
                else:
                    y0 = ((r0 >> 1)+(t0 >> 1)) >> 1, ((r1 >> 1)+(t1 >> 1)) >> 1
                    a0, a1 = (r0 >> 1)-(t0 >> 1), (r1 >> 1)-(t1 >> 1)
                    if inverse:
                        br, bi = (s0 >> 1)-(u1 >> 1), (s1 >> 1)+(u0 >> 1)
                        cr, ci = (s0 >> 1)+(u1 >> 1), (s1 >> 1)-(u0 >> 1)
                    else:
                        br, bi = (s0 >> 1)+(u1 >> 1), (s1 >> 1)-(u0 >> 1)
                        cr, ci = (s0 >> 1)-(u1 >> 1), (s1 >> 1)+(u0 >> 1)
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
        z0 = (r0 >> 1)+(t0 >> 1), (r1 >> 1)+(t1 >> 1)
        z2 = (r0 >> 1)-(t0 >> 1), (r1 >> 1)-(t1 >> 1)
        if inverse:
            z1 = (s0 >> 1)-(u1 >> 1), (s1 >> 1)+(u0 >> 1)
            z3 = (s0 >> 1)+(u1 >> 1), (s1 >> 1)-(u0 >> 1)
        else:
            z1 = (s0 >> 1)+(u1 >> 1), (s1 >> 1)-(u0 >> 1)
            z3 = (s0 >> 1)-(u1 >> 1), (s1 >> 1)+(u0 >> 1)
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


def half(value):
    return float(np.float16(value))


def half_fft(values, radix, inverse):
    """Scalar radix DIT/DIF arithmetic with a binary16 rounding after each operation."""
    data = [half(x) for x in values]
    n = len(data) // 2
    span = n
    while span > (2 if radix == 2 else 4):
        step = span // radix
        for base in range(0, n, span):
            for j in range(step):
                if radix == 2:
                    a, b = base+j, base+j+step
                    ar, ai, br, bi = data[2*a:2*a+2]+data[2*b:2*b+2]
                    dr, di = half(ar-br), half(ai-bi)
                    data[2*a], data[2*a+1] = half(ar+br), half(ai+bi)
                    angle = (1 if inverse else -1)*2*math.pi*j/span
                    c, s = half(math.cos(angle)), half(math.sin(angle))
                    data[2*b] = half(half(dr*c)-half(di*s))
                    data[2*b+1] = half(half(dr*s)+half(di*c))
                else:
                    ids = [base+j+k*step for k in range(4)]
                    (xr,xi),(yr,yi),(zr,zi),(wr,wi) = [data[2*i:2*i+2] for i in ids]
                    add = lambda x,y: half(x+y)
                    sub = lambda x,y: half(x-y)
                    r0,r1,s0,s1 = add(xr,zr),add(xi,zi),sub(xr,zr),sub(xi,zi)
                    t0,t1,u0,u1 = add(yr,wr),add(yi,wi),sub(yr,wr),sub(yi,wi)
                    y0=(add(r0,t0),add(r1,t1))
                    a0,a1=sub(r0,t0),sub(r1,t1)
                    br,bi=add(s0,u1),sub(s1,u0)
                    cr,ci=sub(s0,u1),add(s1,u0)
                    sign = 1 if inverse else -1
                    def multiply(real, imag, k):
                        angle = sign*2*math.pi*j*k/span
                        c,s=half(math.cos(angle)),half(math.sin(angle))
                        return (half(half(real*c)-half(imag*s)),
                                half(half(real*s)+half(imag*c)))
                    y2=multiply(a0,a1,2)
                    y1=multiply(br,bi,1)
                    y3=multiply(cr,ci,3)
                    for i,z in zip(ids,(y0,y2,y1,y3)):
                        data[2*i],data[2*i+1]=z
        span //= radix

    if radix == 2:
        for i in range(0,n,2):
            ar,ai,br,bi=data[2*i:2*i+4]
            z0=(half(ar+br),half(ai+bi))
            z1=(half(ar-br),half(ai-bi))
            if inverse:
                z0=tuple(half(x/n) for x in z0)
                z1=tuple(half(x/n) for x in z1)
            data[2*i:2*i+4]=[*z0,*z1]
    else:
        for base in range(0,n,4):
            (xr,xi),(yr,yi),(zr,zi),(wr,wi)=[data[2*(base+i):2*(base+i)+2] for i in range(4)]
            add=lambda x,y:half(x+y)
            sub=lambda x,y:half(x-y)
            r0,r1,s0,s1=add(xr,zr),add(xi,zi),sub(xr,zr),sub(xi,zi)
            t0,t1,u0,u1=add(yr,wr),add(yi,wi),sub(yr,wr),sub(yi,wi)
            z0=(add(r0,t0),add(r1,t1))
            z2=(sub(r0,t0),sub(r1,t1))
            if inverse:
                z1=(sub(s0,u1),add(s1,u0))
                z3=(add(s0,u1),sub(s1,u0))
            else:
                z1=(add(s0,u1),sub(s1,u0))
                z3=(sub(s0,u1),add(s1,u0))
            if inverse:
                z0=tuple(half(x/n) for x in z0)
                z1=tuple(half(x/n) for x in z1)
                z2=tuple(half(x/n) for x in z2)
                z3=tuple(half(x/n) for x in z3)
            for i,z in zip((base,base+1,base+2,base+3),(z0,z2,z1,z3)):
                data[2*i],data[2*i+1]=z
    return data


def half_radix8(values):
    """A scalar binary16 radix-8 DIF model, with each multiply and add rounded separately."""
    data = [half(x) for x in values]
    n = len(data) // 2
    span = n
    while span >= 8:
        quarter = span // 8
        for base in range(0, n, span):
            for j in range(quarter):
                ids = [base + j + k * quarter for k in range(8)]
                inputs = [complex(*data[2*i:2*i+2]) for i in ids]
                outputs = []
                for k in range(8):
                    real, imag = half(0), half(0)
                    for m, value in enumerate(inputs):
                        angle = -2 * math.pi * m * k / 8
                        c, s = half(math.cos(angle)), half(math.sin(angle))
                        pr = half(half(value.real*c) - half(value.imag*s))
                        pi = half(half(value.real*s) + half(value.imag*c))
                        real, imag = half(real+pr), half(imag+pi)
                    twiddle = -2 * math.pi * j * k / span
                    c, s = half(math.cos(twiddle)), half(math.sin(twiddle))
                    outputs.append((half(half(real*c)-half(imag*s)),
                                    half(half(real*s)+half(imag*c))))
                for i, z in zip(ids, outputs):
                    data[2*i], data[2*i+1] = z
        span //= 8
    return data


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
    values, offsets = [], {}
    for n in sizes:
        offsets[n] = len(values)
        samples = np.rint(rng.uniform(-0.02, 0.02, (n, 2))*scale).astype(np.int64)
        values.extend(int(x) for x in samples.reshape(-1))
    return values, offsets


def decode_inputs(values, kind):
    if kind == "f32":
        return [struct.unpack("<f", struct.pack("<I", x))[0] for x in values]
    if kind == "f16":
        return [float(np.asarray(x, dtype=np.uint16).view(np.float16)) for x in values]
    return values


def reference(values, kind, radix, n, inverse, bitreverse):
    if kind in ("f32", "f16"):
        samples = np.asarray(values, dtype=np.float64).reshape(n, 2)
        complex_input = samples[:, 0] + 1j*samples[:, 1]
        if kind == "f16":
            output = half_fft(values, radix, inverse)
            output = np.asarray(output, dtype=np.float16)
        else:
            result = np.fft.ifft(complex_input) if inverse else np.fft.fft(complex_input)
            output = np.column_stack((result.real, result.imag)).astype(np.float32).reshape(-1)
        if not bitreverse:
            width = int(math.log2(n))
            order = [reverse_bits(i, width) for i in range(n)]
            output = np.asarray(output).reshape(n,2)[order].reshape(-1)
        return output.tolist()
    source = list(values)
    output = (radix2_fixed(source, 15 if kind == "q15" else 31, inverse) if radix == 2 else
              radix4_q15(source, inverse) if kind == "q15" else radix4_q31(source, inverse))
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
    for kind, bits in (("q15",15), ("q31",31)):
        inputs[kind], offsets = fixed_input(rng, bits, sizes)
        files[f"Inputs1_{kind}.txt"] = render(kind, inputs[kind])
    for radix, lengths in ((2,RADIX2),(4,RADIX4)):
        configs[radix] = [(n, offsets[n]) for n in lengths]
        files[f"SizesRadix{radix}_u32.txt"] = render("u32", [x for row in configs[radix] for x in row])

    for kind in ("f32","f16","q15","q31"):
        raw = inputs[kind]
        decoded = decode_inputs(raw, kind)
        refs = {2: [], 4: []}
        for radix,lengths in ((2,RADIX2),(4,RADIX4)):
            for inverse in (False,True):
                for bitreverse in (False,True):
                    for n in lengths:
                        offset=offsets[n]
                        source=decoded[offset:offset+2*n]
                        refs[radix].extend(reference(source,kind,radix,n,inverse,bitreverse))
            encoded = refs[radix]
            if kind == "f32":
                encoded = [f32_bits(value) for value in encoded]
            elif kind == "f16":
                encoded = [f16_bits(value) for value in encoded]
            files[f"RefRadix{radix}_{kind}.txt"] = render(kind, encoded)
    f16 = decode_inputs(inputs["f16"], "f16")
    offset = offsets[64]
    radix8 = half_radix8(f16[offset:offset+128])
    order = [reverse_bits(i, 6) for i in range(64)]
    radix8 = [x for i in order for x in radix8[2*i:2*i+2]]
    files["RefRadix8_f16.txt"] = render("f16", [f16_bits(x) for x in radix8])
    return files


def generate():
    os.makedirs(FOLDER, exist_ok=True)
    for name, contents in patterns().items():
        with open(os.path.join(FOLDER,name),"w",encoding="ascii",newline="\n") as out:
            out.write(contents)


if __name__ == "__main__":
    generate()
