#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the small- and large-magnitude regression of arm_cmplx_mag_f16 on Corstone-300 (M55).

The Helium kernel takes the square root of the float16 sum of squares with a Newton iteration on 1/sqrt(sum),
whose estimate it squares. For a magnitude under 3.7e-3 that square left the float16 range and the result was 0
or +inf; for a sum of squares beyond the float16 range (+inf) its loop returned NaN, where the plain C path and
its own tail return +inf. The image runs every finite float16 magnitude, with a zero imaginary part and with two
equal parts, in whole vectors and through the predicated tail, and 28 edge and remainder cases.

The expected values are computed here in exact arithmetic (intervals): a result is right when it is, within the
relative error of Arm's ComplexTestsF16 suite (REL), the square root of a float16 sum of the two squares, in any
of the orders a path may round them (sums), and +inf when that sum is beyond the float16 range. Each such sum
gives an interval of float16 bit patterns, and the image accepts an output only inside one of them: where the sum
is a few units of the smallest subnormal the intervals of two sums do not meet, and a value between them is wrong;
near 65520 one order may give a finite sum and another +inf. The image compares integers.

Two images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve, the kernel's plain C
path); each must pass. The regression compiles with the given compiler (Arm GNU or an ATfE clang) and the
library's -ffast-math, and links with an Arm GNU toolchain.

Negative control: pass an unmodified upstream arm_cmplx_mag_f16.c through --source. The Helium image must then
report the kernel failing, with no other FAIL line and no PASS line, and the scalar image must pass
(control_verdict).
"""
import argparse
from fractions import Fraction
import os
import random
import re
import struct
import subprocess
from pathlib import Path

KERNEL = 'arm_cmplx_mag_f16.c'
FUNCTION = 'arm_cmplx_mag_f16'
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
# ComplexTestsF16.cpp: REL_ERROR of test_cmplx_mag_f16, |a - b| / ((|a| + |b|) / 2) <= rel.
REL = Fraction(6, 100)
LANES = 8
SIZES = list(range(0, 10)) + [15, 16, 17, 23]
MAX_FINITE = 0x7BFF
INFINITY = 0x7C00
# Sweeps: (name, imaginary part as a function of the real part's bits). The image forms the inputs itself.
SWEEPS = (('imaginary 0', lambda bits: 0), ('equal parts', lambda bits: bits))
FAIL_SUMMARY = re.compile(r'FAIL: (\S+) (\d+) of \d+ cases \((\d+) elements\), (\d+) of \d+ sweep inputs')


def f16_from_bits(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def f16_bits(value):
    return struct.unpack('<H', struct.pack('<e', value))[0]


def exact(bits):
    """The magnitude of a finite float16, exactly."""
    return Fraction(f16_from_bits(bits & 0x7FFF))


def round_f16(x):
    """The bits of the float16 nearest to a non-negative rational, ties to even; INFINITY beyond the range."""
    if x == 0:
        return 0
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** exponent > x:
        exponent -= 1
    ulp = Fraction(2) ** (max(exponent, -14) - 10)
    quotient = x / ulp
    n = quotient.numerator // quotient.denominator
    rest = quotient - n
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and n & 1):
        n += 1
    value = n * ulp
    return INFINITY if value >= 65520 else f16_bits(float(value))


def sums(re_bits, im_bits):
    """The float16 sums of the two squares a path may form: either square, both or neither rounded first;
    INFINITY for a square or a sum beyond the float16 range. None for an infinite or NaN input."""
    if max(re_bits & 0x7FFF, im_bits & 0x7FFF) > MAX_FINITE:
        return None
    a, b = exact(re_bits) ** 2, exact(im_bits) ** 2
    found = set()
    for x in (a, round_f16(a)):
        for y in (b, round_f16(b)):
            if INFINITY in (x, y):
                found.add(INFINITY)
            else:
                x_value = x if isinstance(x, Fraction) else exact(x)
                y_value = y if isinstance(y, Fraction) else exact(y)
                found.add(round_f16(x_value + y_value))
    return sorted(found)


def interval(sum_bits):
    """(lowest, highest) float16 bits within REL of the square root of the float16 sum, or None when there is
    none. The root of an infinite sum is +inf alone.

    r is within REL of sqrt(s) when sqrt(s) * (2 - REL) / (2 + REL) <= r <= sqrt(s) * (2 + REL) / (2 - REL)."""
    if sum_bits == INFINITY:
        return (INFINITY, INFINITY)
    low = exact(sum_bits) * ((2 - REL) / (2 + REL)) ** 2
    high = exact(sum_bits) * ((2 + REL) / (2 - REL)) ** 2

    def first(holds):
        lo, hi = 0, MAX_FINITE + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if holds(exact(mid) ** 2):
                hi = mid
            else:
                lo = mid + 1
        return lo

    lowest = first(lambda square: square >= low)
    highest = first(lambda square: square > high) - 1
    return (lowest, highest) if lowest <= highest <= MAX_FINITE else None


def intervals(re_bits, im_bits):
    """The intervals of float16 bits of a right result, ascending and apart: one for each sum of squares a path
    may form, those that overlap or touch joined. None for an infinite or NaN input."""
    candidates = sums(re_bits, im_bits)
    if candidates is None:
        return None
    out = []
    for found in (interval(s) for s in candidates):
        if found is None:
            return None
        if out and found[0] <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], found[1]))
        else:
            out.append(found)
    return out


def accepted(found, value):
    """Whether the image accepts the output bits: inside one of the intervals."""
    return any(low <= value <= high for low, high in found)


def sweep_limit(imaginary):
    """The number of real-part bit patterns, from 0, that are finite."""
    lo, hi = 0, INFINITY
    while lo < hi:
        mid = (lo + hi) // 2
        if sums(mid, imaginary(mid)) is None:
            hi = mid
        else:
            lo = mid + 1
    return lo


def sweep_intervals(imaginary):
    return [intervals(bits, imaginary(bits)) for bits in range(sweep_limit(imaginary))]


def edges():
    """(real, imaginary) bits: zeros, subnormals, the magnitudes where the iteration left the float16 range (under
    3.7e-3), the smallest normal sum of squares (2^-7 squared), ordinary values, the largest finite squares, sums
    of squares beyond the float16 range, and pairs with two intervals."""
    values = [0x0000, 0x8000, 0x0001, 0x0200, 0x03FF, 0x0400, 0x09A9, 0x0C00, 0x0CE7, 0x1000, 0x1400, 0x183B,
              0x1BA3, 0x1BA4, 0x1FFF, 0x2000, 0x2001, 0x2400, 0x3000, 0x3C00, 0xBC00, 0x4900, 0x5640, 0x5A80,
              0x5BFF, 0x5C00, 0xDC00, 0x6000, 0x7BFF, 0xFBFF]
    pairs = [(v, 0) for v in values] + [(0, v) for v in values[2:]]
    pairs += [(a, b) for a in (0x0CE7, 0x1400, 0x1BA4, 0x2000, 0x9000) for b in (0x0001, 0x0C00, 0x1800, 0x9C00)]
    pairs += [(0x3C00, 0x3C00), (0x5640, 0x5640), (0x4200, 0xC400), (0x0C00, 0x3C00)]
    # Sums of squares either side of the float16 range (180.875 and 181 twice), beyond it, and by the order of the
    # roundings within it or beyond it, which gives a finite interval and +inf.
    pairs += [(0x59A7, 0x59A7), (0x59A8, 0xD9A8), (0x7BFF, 0x7BFF), (0x5BD9, 0x522F), (0xDBE0, 0x51A0)]
    # Two equal squares of about half a unit of the smallest subnormal: their sum is that unit or two of them, or
    # zero or one, by the order of the roundings, and the intervals of the two roots are apart.
    pairs += [(0x0A00, 0x0A00), (0x0A00, 0x8A00), (0x0801, 0x0801), (0x09A8, 0x89A8)]
    return [p for p in pairs if intervals(*p) is not None]


def vector_lanes(values):
    """Pads with leading values to whole vectors, so that every value meets the Helium loop and none only its
    tail (the n-length cases cover the tail)."""
    return values + values[:-len(values) % LANES]


def cases():
    """[(name, [(real, imaginary) bits])]: the edges in whole vectors, then blocks of every remainder drawn from
    the edges and from random small and ordinary magnitudes."""
    rng = random.Random(1600)
    pool = edges()

    def draw():
        if rng.random() < 0.5:
            return rng.choice(pool)
        while True:
            pair = tuple(rng.randrange(0x0001, 0x5800) | rng.choice((0, 0x8000)) for _ in range(2))
            if intervals(*pair) is not None:
                return pair

    out = [('edges', vector_lanes(pool))]
    for repeat in range(2):
        out += [(f'n{n}{"ab"[repeat]}', [draw() for _ in range(n)]) for n in SIZES]
    return out[:1] + [c for c in out[1:] if c[1] or c[0] == 'n0a']


def probes(tables):
    """[(table, index, output bits, accepted)] for the image to try on its own check before it trusts it: the
    ends of every interval of an input, the values one outside them, and the middle of each gap between two."""
    out = []
    for t, rows in enumerate(tables):
        several = [i for i, found in enumerate(rows) if len(found) > 1]
        chosen = sorted(set(several[:3] + several[-2:] + [0, len(rows) // 2, len(rows) - 1]))
        for index in chosen:
            found = rows[index]
            values = {v for low, high in found for v in (low, high, low - 1, high + 1)}
            values |= {(found[k][1] + found[k + 1][0]) // 2 for k in range(len(found) - 1)}
            out += [(t, index, v, int(accepted(found, v))) for v in sorted(values) if 0 <= v <= 0xFFFF]
    return out


def table(name, rows):
    """The first interval of every row, and the further intervals as (row, low, high) sorted by row."""
    first = [found[0] for found in rows]
    extra = [(i, low, high) for i, found in enumerate(rows) for low, high in found[1:]]
    lines = [', '.join(f'{{0x{lo:04X}U, 0x{hi:04X}U}}' for lo, hi in first[i:i + 6]) for i in range(0, len(first), 6)]
    more = [', '.join(f'{{{i}U, 0x{lo:04X}U, 0x{hi:04X}U}}' for i, lo, hi in extra[k:k + 5])
            for k in range(0, len(extra), 5)] or ['{0U, 0U, 0U}']
    return [f'static const cm16_bounds_t {name}[{max(1, len(first))}] = {{\n    '
            + (',\n    '.join(lines) or '{0U, 0U}') + '\n};',
            f'static const cm16_extra_t {name}_EXTRA[{max(1, len(extra))}] = {{\n    ' + ',\n    '.join(more) + '\n};',
            f'{{{name}, {name}_EXTRA, {len(first)}U, {len(extra)}U}}']


def header(plan, sweeps):
    """sweeps: the intervals of every input of each sweep. Table 0 of the image is the cases', then the sweeps'."""
    data, rows = [], []
    for name, pairs in plan:
        rows.append(f'    {{"{name}", {len(data)}U, {len(pairs)}U}}')
        data += pairs
    tables = [[intervals(*p) for p in data]] + list(sweeps)
    if any(len(t) > 0xFFFF for t in tables):
        raise ValueError('a table has more rows than its 16-bit row numbers hold')
    text = [f'#define CM16_MAX_N {max(248, max(len(p) for _, p in plan))}U',
            f'#define CM16_CASE_COUNT {len(plan)}U',
            f'#define CM16_SWEEP_COUNT {len(sweeps)}U',
            'typedef struct {\n    uint16_t low;\n    uint16_t high;\n} cm16_bounds_t;',
            'typedef struct {\n    uint16_t row;\n    uint16_t low;\n    uint16_t high;\n} cm16_extra_t;',
            'typedef struct {\n    const cm16_bounds_t *first;\n    const cm16_extra_t *extra;\n    uint32_t rows;\n'
            '    uint32_t extras;\n} cm16_table_t;',
            'typedef struct {\n    uint16_t table;\n    uint16_t row;\n    uint16_t value;\n    uint16_t accepted;\n'
            '} cm16_probe_t;',
            'typedef struct {\n    const char *name;\n    uint32_t offset;\n    uint32_t n;\n} cm16_case_t;',
            f'static const uint16_t CM16_IN[{2 * len(data)}] = {{\n'
            + ',\n'.join(f'    0x{a:04X}U, 0x{b:04X}U' for a, b in data) + '\n};',
            'static const cm16_case_t CM16_CASES[] = {\n' + ',\n'.join(rows) + '\n};']
    entries = []
    for k, found in enumerate(tables):
        first, extra, entry = table('CM16_EXPECTED' if k == 0 else f'CM16_SWEEP_{k - 1}', found)
        text += [first, extra]
        entries.append(entry)
    text.append('static const cm16_table_t CM16_TABLES[] = {\n    ' + ',\n    '.join(entries) + '\n};')
    tried = probes(tables)
    text.append(f'static const cm16_probe_t CM16_PROBES[{len(tried)}] = {{\n'
                + ',\n'.join(f'    {{{t}U, {i}U, 0x{v:04X}U, {a}U}}' for t, i, v, a in tried) + '\n};')
    return '\n'.join(text) + '\n'


def pass_line(case_count, sweep_inputs, image):
    return f'PASS: {case_count} complex magnitude cases, {sweep_inputs} sweep inputs ({image})'


def scalar_kernel_flags(cflags):
    """The scalar image's flags for the kernel: its plain C path as the test framework's variant F builds it.
    Under -mcpu=cortex-m55+nomve Arm GNU 14.3.1 loads a float16 with the Advanced SIMD VLD1, which is undefined
    on the M55. The test itself handles float16 values as bits and is built for +nomve."""
    return ['-mcpu=cortex-m55' if f.startswith('-mcpu=') else f for f in cflags] + ['-DARM_MATH_AUTOVECTORIZE']


def control_verdict(image, log, expected):
    """None when a negative control's image behaved as required, else the reason it did not.

    The upstream kernel differs in its Helium path only. The Helium image must print the kernel's summary FAIL
    line, with failing cases and failing sweep inputs, no other FAIL line and no PASS line; the scalar image
    must pass."""
    lines = [line.strip() for line in log.splitlines()]
    fails = [x for x in lines if x.startswith('FAIL:')]
    passes = [x for x in lines if x.startswith('PASS:')]
    if image != 'helium':
        return None if passes == [expected] and not fails else 'did not pass'
    if passes:
        return 'reported PASS'
    matches = [FAIL_SUMMARY.fullmatch(x) for x in fails]
    other = [x for x, m in zip(fails, matches) if m is None]
    if other:
        return f'unexpected FAIL lines: {other}'
    if len(matches) != 1 or matches[0].group(1) != FUNCTION:
        return f'{len(matches)} summaries, expected one for {FUNCTION}'
    if any(int(matches[0].group(k)) == 0 for k in (2, 3, 4)):
        return 'the cases or the sweeps did not fail'
    return None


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
    parser.add_argument('--source', type=Path,
                        help=f'Upstream {KERNEL} replacing the checkout file (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    if args.source is not None and (args.source.name != KERNEL or not args.source.is_file()):
        parser.error(f'--source must be an existing copy of {KERNEL}')
    control = args.source is not None
    kernel = args.source.resolve() if control else repo / 'Source/ComplexMathFunctions' / KERNEL
    plan = cases()
    sweeps = [sweep_intervals(imaginary) for _, imaginary in SWEEPS]
    build_root = args.build_dir.resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    (build_root / 'cmplx_mag_f16_cases.h').write_text(header(plan, sweeps))
    includes = [build_root, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                device / 'Include']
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
    for image, cpu in BUILDS:
        build = build_root / image
        build.mkdir(exist_ok=True)
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        cflags += ['-I' + str(Path(i).resolve()) for i in includes]
        # (source, object, flags): the kernel, the test and the console.
        units = [(kernel, build / 'arm_cmplx_mag_f16.o', cflags if image == 'helium' else scalar_kernel_flags(cflags)),
                 (here / 'mve_cmplx_mag_f16_small.c', build / 'mve_cmplx_mag_f16_small.o', cflags),
                 (here / 'corstone300_console.c', build / 'corstone300_console.o', cflags)]
        for source, obj, flags in units:
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
        elf = build / 'mve_cmplx_mag_f16_small.elf'
        subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *[str(o) for _, o, _ in units],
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(f'== {image} ({cpu})\n{log}')
        expected = pass_line(len(plan), 2 * sum(len(s) for s in sweeps), image)
        # The UART shutdown path returns zero even when the test reports failure.
        if control:
            reason = control_verdict(image, log, expected)
            if reason:
                problems.append(f'{image}: {reason}')
        elif result.returncode or 'FAIL:' in log or expected not in [x.strip() for x in log.splitlines()]:
            problems.append(f'{image}: did not pass')
    if control:
        if problems:
            print('negative control did not fail as expected; ' + '; '.join(problems))
            return 1
        print(f'negative control failed as expected: helium {FUNCTION}; scalar passes')
        return 0
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
