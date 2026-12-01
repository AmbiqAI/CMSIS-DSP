#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the float-to-Q exactness regression (arm_float_to_q7, arm_float_to_q15, arm_float_to_q31,
arm_f16_to_q15) on Corstone-300 (M55).

Expected outputs are the scalar paths' arithmetic, modelled in Python: the input times 2^7, 2^15 or 2^31 in the
input's format; with ARM_MATH_ROUNDING, plus 0.5 when that product is greater than zero and minus 0.5 otherwise,
again in the input's format; then truncation toward zero and saturation. A Python float is a binary64, in which
the product (by a power of two) and the sum with 0.5 of any binary32 or binary16 value below 2^52 are exact, so
rounding that exact value once to the narrow format with struct's 'f' or 'e' packing (round to nearest even,
overflow to infinity) is the target's single binary32 or binary16 operation; above 2^52 the sum is the product.

The C cast behind the truncation is undefined for a NaN and for a value outside the integer type it casts to
(q31_t for q7 and q15, q15_t for q7 with ARM_MATH_ROUNDING, q63_t for q31). The Helium kernels convert every
input with VCVT, which returns 0 for a NaN and saturates, and the expected value there is that result; the Helium
images check it, the scalar images report what they return for those inputs on INFO lines without checking it.

Four images are built and run: Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve), each without and
with -DARM_MATH_ROUNDING; all must pass. The regression compiles with the given compiler (Arm GNU or ATfE clang)
and links with an Arm GNU toolchain. For the negative control, pass unmodified upstream copies of the kernels
through --source; each replaces the checkout's file of the same name, both Helium images must then report a
failure for every replaced kernel and both scalar images must still pass.
"""
import argparse
import math
import os
import random
import re
import struct
import subprocess
from pathlib import Path

SU = 'SupportFunctions/'
KERNELS = [SU + f for f in ('arm_float_to_q7.c', 'arm_float_to_q15.c', 'arm_float_to_q31.c', 'arm_f16_to_q15.c')]
# name: (shift, width of the C cast's integer type without / with ARM_MATH_ROUNDING, output width)
FLOAT_KERNELS = {'q7': (7, 32, 16, 8), 'q15': (15, 32, 32, 16), 'q31': (31, 64, 64, 32)}
F16_SHIFT, F16_CAST_BITS, F16_OUT_BITS = 15, 32, 16
SIZES = tuple(range(10)) + (15, 16, 17, 31, 32, 33, 255)
F16_POOL = 65536
F16_KERNEL = 'arm_f16_to_q15.c'
BUILDS = (('helium', 'cortex-m55', False), ('helium-rounding', 'cortex-m55', True),
          ('scalar', 'cortex-m55+nomve', False), ('scalar-rounding', 'cortex-m55+nomve', True))
INF_BITS, QNAN_BITS = 0x7F800000, 0x7FC00000


def narrow(value, code):
    """A binary64 rounded to binary32 ('f') or binary16 ('e'): to nearest even, overflow to infinity."""
    try:
        return struct.unpack('<' + code, struct.pack('<' + code, value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def f32_from_bits(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def f32_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def f16_from_bits(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def scaled(x, shift, rounding, code):
    """The value the scalar path casts: x * 2^shift, then +-0.5 with ARM_MATH_ROUNDING, each rounded to the
    format named by code."""
    v = narrow(x * 2.0 ** shift, code)
    if rounding:
        v = narrow(v + (0.5 if v > 0.0 else -0.5), code)
    return v


def convert(v, cast_bits, out_bits):
    """(VCVT toward zero and saturation of v to out_bits, whether a C cast of v to cast_bits is undefined)."""
    lo, hi = -2 ** (out_bits - 1), 2 ** (out_bits - 1) - 1
    if math.isnan(v):
        return 0, True
    if math.isinf(v):
        return (hi if v > 0 else lo), True
    t = int(v)
    return min(max(t, lo), hi), not -2 ** (cast_bits - 1) <= t < 2 ** (cast_bits - 1)


def float_to_q(kernel, bits, rounding):
    shift, cast, cast_rounding, out = FLOAT_KERNELS[kernel]
    return convert(scaled(f32_from_bits(bits), shift, rounding, 'f'), cast_rounding if rounding else cast, out)


def f16_to_q15(bits, rounding):
    return convert(scaled(f16_from_bits(bits), F16_SHIFT, rounding, 'e'), F16_CAST_BITS, F16_OUT_BITS)


def neighbours(bits):
    """The binary32 bit pattern and the patterns one step below and above it in value."""
    def key(b):
        return -(b & 0x7FFFFFFF) if b >> 31 else b

    def pattern(k):
        return (-k | 0x80000000) if k < 0 else k

    k = key(bits)
    return [pattern(k - 1), bits, pattern(k + 1)]


def pool():
    """The float32 inputs, as bit patterns."""
    rng = random.Random(15)
    out = []

    def around(value):
        for sign in (1.0, -1.0):
            out.extend(neighbours(f32_bits(narrow(sign * value, 'f'))))

    # Either side of the integers and of the .5 ties of each scale.
    q7 = list(range(131))
    q15 = (list(range(9)) + [2 ** m + d for m in range(4, 15) for d in (-1, 0, 1)] + list(range(32765, 32771))
           + [rng.randrange(32768) for _ in range(24)])
    q31 = (list(range(5)) + [2 ** m + d for m in (8, 16, 22, 23) for d in (-1, 0, 1)]
           + [rng.randrange(2 ** 23) for _ in range(16)])
    for shift, integers in ((7, q7), (15, q15), (31, q31)):
        for k in integers:
            around(k / 2.0 ** shift)
            around((k + 0.5) / 2.0 ** shift)
    # Q31 integers of 24 significant bits: adding 0.5f to an odd one is a tie that rounds to the even neighbour.
    for k in [2 ** 23 + 1, 2 ** 23 + 3, 2 ** 24 - 3, 2 ** 24 - 1] + [rng.randrange(2 ** 23, 2 ** 24) | 1
                                                                 for _ in range(12)]:
        around(k / 2.0 ** 31)
    # Full scale, then the limits of the C casts (2^15, 2^31 and 2^63 after scaling) and of the float product.
    for value in (1.0, 2.0, 127.0 / 128, 32767.0 / 32768, 255.0, 256.0, 32767.5 / 128, 65535.0, 65536.0,
                  2.0 ** 24, 2.0 ** 31, 2.0 ** 32, 2.0 ** 33, 2.0 ** 40, 2.0 ** 63, 2.0 ** 64, 2.0 ** 96, 2.0 ** 97,
                  2.0 ** 112, 2.0 ** 113, 2.0 ** 120, 2.0 ** 121, 2.0 ** 127, 2.0 ** 24 / 2 ** 31,
                  (2.0 ** 24 + 2) / 2 ** 31, 2.0 ** 30 / 2 ** 31):
        around(value)
    for bits in (0x7F7FFFFF, INF_BITS, QNAN_BITS, 0x7F800001, 0x7FFFFFFF, 0x7FA00000):
        out.extend([bits, bits | 0x80000000])
    # Zeros, subnormals and the smallest normals.
    for bits in (0, 1, 2, 0x00400000, 0x007FFFFF, 0x00800000, 0x00800001):
        out.extend([bits, bits | 0x80000000])
    out.extend(rng.getrandbits(32) for _ in range(512))
    out.extend(f32_bits(narrow(rng.uniform(-1.0, 1.0), 'f')) for _ in range(512))
    out.extend(f32_bits(narrow(rng.uniform(-2.5, 2.5), 'f')) for _ in range(128))
    return out


def step(n):
    """Distance between the blocks of n elements taken from the float32 pool."""
    if n == 0:
        return 97
    if n < 10:
        return n
    return 7 if n < 64 else 37


def f16_step(n):
    return n if n else 4099


def starts(n, stride, size):
    """Block starts as the image walks them: every stride, then a last block ending at the pool's end."""
    out, start = [], 0
    while True:
        out.append(start)
        if start + n >= size:
            return out
        start = min(start + stride, size - n)


def plan(size, stride):
    return [(n, stride(n)) for n in SIZES if n <= size]


def case_count(size, stride):
    return sum(len(starts(n, s, size)) for n, s in plan(size, stride))


def header(inputs, rounding, image):
    def table(ctype, name, values, fmt, per_line=8):
        body = ',\n'.join('    ' + ', '.join(fmt(v) for v in values[i:i + per_line])
                          for i in range(0, len(values), per_line))
        return f'static const {ctype} {name}[{len(values)}] = {{\n{body}\n}};\n'

    def plan_table(name, rows):
        body = '\n'.join(f'    {{{n}U, {s}U}},' for n, s in rows)
        return f'static const f2q_plan_t {name}[{len(rows)}] = {{\n{body}\n}};\n'

    text = (f'#define F2Q_IMAGE "{image}"\n#define F2Q_HELIUM {int(image.startswith("helium"))}\n'
            f'#define F2Q_ROUNDING {int(rounding)}\n#define F2Q_POOL {len(inputs)}U\n#define F2Q_MAX_N {max(SIZES)}U\n'
            'typedef struct {\n    uint32_t n;\n    uint32_t step;\n} f2q_plan_t;\n')
    text += table('uint32_t', 'F2Q_IN', inputs, lambda v: f'0x{v:08X}U')
    undefined = [0] * len(inputs)
    for bit, (kernel, ctype) in enumerate((('q7', 'q7_t'), ('q15', 'q15_t'), ('q31', 'q31_t'))):
        results = [float_to_q(kernel, b, rounding) for b in inputs]
        for i, (_, undef) in enumerate(results):
            undefined[i] |= int(undef) << bit
        bits = FLOAT_KERNELS[kernel][3]
        text += table(ctype, f'F2Q_EXPECTED_{kernel.upper()}', [v for v, _ in results],
                      lambda v, bits=bits, ctype=ctype: f'({ctype})0x{v & (2 ** bits - 1):0{bits // 4}X}')
    text += table('uint8_t', 'F2Q_UNDEFINED', undefined, str, 16)
    results = [f16_to_q15(b, rounding) for b in range(F16_POOL)]
    text += table('q15_t', 'F2Q_EXPECTED_F16', [v for v, _ in results], lambda v: f'(q15_t)0x{v & 0xFFFF:04X}', 12)
    packed = [sum(int(results[i + j][1]) << j for j in range(8)) for i in range(0, F16_POOL, 8)]
    text += table('uint8_t', 'F2Q_UNDEFINED_F16', packed, str, 24)
    text += plan_table('F2Q_PLAN', plan(len(inputs), step)) + plan_table('F2Q_PLAN_F16', plan(F16_POOL, f16_step))
    return text


def total_cases(inputs):
    return 3 * case_count(len(inputs), step) + case_count(F16_POOL, f16_step)


def scalar_f16_flags(cflags):
    """The scalar image's flags for arm_f16_to_q15.c: its plain C path as the test framework's variant F
    builds it. Under -mcpu=cortex-m55+nomve Arm GNU 14.3.1 loads a float16 with the Advanced SIMD VLD1, which
    is undefined on the M55."""
    return ['-mcpu=cortex-m55' if f.startswith('-mcpu=') else f for f in cflags] + ['-DARM_MATH_AUTOVECTORIZE']


def control_verdict(image, log, replaced, expected):
    """None when a negative control's image behaved as required, else the reason it did not.

    replaced holds the replaced kernels' function names. A Helium image must report each of them failing and
    must not pass; a scalar image, whose paths the fix leaves alone, must pass."""
    lines = [line.strip() for line in log.splitlines()]
    if not image.startswith('helium'):
        return None if expected in lines and not any(x.startswith('FAIL:') for x in lines) else 'did not pass'
    undetected = [k for k in replaced if not any(re.fullmatch(rf'FAIL: {k} \d+ of \d+ cases \(\d+ elements\)', x)
                                                 for x in lines)]
    if undetected:
        return 'no failure reported for ' + ', '.join(undetected)
    return 'reported PASS' if any(x.startswith('PASS:') for x in lines) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True, help='CMSIS/Core directory')
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'Testing/cmake/target/corstone300_tests.ld',
                        help='Linker script (default: the Corstone-300 layout of Testing/cmake/target)')
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument('--fvp-root', type=Path, help='Corstone-300 model package root')
    model.add_argument('--fvp', type=Path, help='FVP_Corstone_SSE-300_Ethos-U55 executable (instead of --fvp-root)')
    parser.add_argument('--compiler', default='arm-none-eabi-gcc',
                        help='arm-none-eabi-gcc, or an ATfE clang (compiles with --target=arm-none-eabihf)')
    parser.add_argument('--linker', default='arm-none-eabi-gcc', help='Arm GNU driver used to link')
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='Upstream kernel replacing the checkout file of the same name (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(s).name for s in KERNELS}
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    replaced = sorted(Path(name).stem for name in replacements)
    sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in KERNELS]
    sources += [here / 'mve_float_to_q_exact.c', here / 'corstone300_console.c']
    inputs = pool()
    total = total_cases(inputs)
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    problems = []
    for image, cpu, rounding in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'float_to_q_cases.h').write_text(header(inputs, rounding, image))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
        if rounding:
            cflags.append('-DARM_MATH_ROUNDING')
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in [build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                        device / 'Include']:
            cflags += ['-I' + str(include.resolve())]
        objects = []
        for source in sources:
            obj = build / (source.stem + '.o')
            flags = scalar_f16_flags(cflags) if source.name == F16_KERNEL and cpu != 'cortex-m55' else cflags
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_float_to_q_exact.elf'
        subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *objects,
                        str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                        '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                        '-I' + str(device / 'Include'),
                        '-L' + str(args.platform_linker.resolve().parent), '-T' + str(args.platform_linker.resolve()),
                        '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
        cmd = [str(model_exe), '-a', str(elf)]
        for setting in ['mps3_board.visualisation.disable-visualisation=1',
                        'mps3_board.uart0.out_file=-', 'mps3_board.uart0.unbuffered_output=1',
                        'mps3_board.uart0.shutdown_on_eot=1', 'mps3_board.uart0.shutdown_tag=EXITTHESIM']:
            cmd += ['-C', setting]
        for port in [0, 1, 2, 5]:
            cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        expected = f'PASS: {total} float-to-Q cases ({image})'
        # The UART shutdown path returns zero even when the test reports failure.
        if replaced:
            reason = control_verdict(image, log, replaced, expected)
            if reason:
                problems.append(f'{image}: {reason}')
        elif result.returncode or 'FAIL:' in log or expected not in log:
            problems.append(f'{image}: did not pass')
    if replaced:
        if problems:
            print('negative control did not fail as expected; ' + '; '.join(problems))
            return 1
        print(f'negative control failed as expected for {", ".join(replaced)} (both Helium images); '
              'both scalar images pass')
        return 0
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
