#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the spline and sort bounds regression (arm_spline_f32, arm_sort_f32 with its six algorithms and
arm_merge_sort_f32) on Corstone-300 (M55).

Every buffer of a call sits against an MPU-inaccessible guard, once with its end at the guard and once with its
start, so a read or a write outside the documented buffers faults; a SysTick deadline reports a call that does
not return. Expected outputs are exact:
- a sort only moves its inputs, so the reference is Python's sorted(); the inputs are multiples of 1/8 with one
  kind of zero and no NaN, so ties cannot show;
- the spline cases use nodes and queries that are multiples of 1/2, integer b, c and d and y values that are odd
  multiples of 1/16, so every product and partial sum of a(i) + b(i)t + c(i)t^2 + d(i)t^3 is a float32 and the
  result is the same in any evaluation order, fused or not, and never zero. The cases that go through
  arm_spline_init_f32 use collinear points at power-of-two spacings, for which the init arithmetic is exact
  (b = slope, c = d = 0).
The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. Two
images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve); the kernels are plain C
in both. For the negative control, pass unmodified upstream copies of the kernels through --source: each one is
built into images of its own, in place of the checkout's file of the same name, and must make both fail in the
way CONTROL_FAILURE states: every pattern of the kernel must match a line of the log.
"""
import argparse
from fractions import Fraction
import os
import random
import re
import struct
import subprocess
from pathlib import Path

IN, SU = 'InterpolationFunctions/', 'SupportFunctions/'
# The kernels a negative control can replace, and how the upstream copy of each must fail.
CONTROL_FAILURE = {
    IN + 'arm_spline_interp_f32.c': (r'FAIL: arm_spline_f32 .*: access \d+ bytes past the end of xq',),
    SU + 'arm_bubble_sort_f32.c': (r'FAIL: arm_bubble_sort_f32 blockSize=0 .*: access \d+ bytes past the end of '
                                   r'(pSrc|pDst)',),
    SU + 'arm_selection_sort_f32.c': (r'FAIL: arm_selection_sort_f32 blockSize=0 .*: did not return in \d+ x 2\^24 '
                                      r'SysTick cycles',),
    # Upstream leaves a length that is not a power of two unsorted, merges a descending sort in ascending order
    # from four elements and counts its passes in 16 bits.
    SU + 'arm_bitonic_sort_f32.c': (r'FAIL: arm_bitonic_sort_f32 blockSize=3 dir=1 .*: output \d+ got '
                                    r'0x[0-9a-f]{8} expected 0x[0-9a-f]{8}',
                                    r'FAIL: arm_bitonic_sort_f32 blockSize=4 dir=0 .*: output \d+ got '
                                    r'0x[0-9a-f]{8} expected 0x[0-9a-f]{8}',
                                    r'FAIL: arm_bitonic_sort_f32 blockSize=32768 .*: did not return in \d+ x 2\^24 '
                                    r'SysTick cycles'),
}
KERNELS = list(CONTROL_FAILURE)
OTHERS = [IN + 'arm_spline_interp_init_f32.c'] + [SU + f'arm_{k}_f32.c' for k in (
    'sort', 'sort_init', 'heap_sort', 'insertion_sort', 'quick_sort', 'merge_sort', 'merge_sort_init')]
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))

# Sorts. The algorithm numbers are arm_sort_alg's; MERGE stands for arm_merge_sort_f32.
SORT_NAMES = ('bitonic', 'bubble', 'heap', 'insertion', 'quick', 'selection', 'merge')
BITONIC, MERGE = 0, 6
DESCENDING, ASCENDING = 0, 1
# Every power of two that a guarded block of the image holds, the sizes next to them and two between them.
SORT_SIZES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64)
SEGMENT = 72
# (size, direction) of the sorts of a permutation of 0..n-1 that the image runs in place with the bitonic sort.
# arm_bitonic_sort_f32 counted its passes in 16 bits: from 32768 elements the pass size wrapped to 0 and the call
# never returned. The other rows are a descending sort and lengths that are not powers of two beyond one block.
BITONIC_LARGE = ((32768, ASCENDING), (65536, ASCENDING), (65536, DESCENDING), (1000, ASCENDING), (40000, DESCENDING))
BITONIC_MULTIPLIER = 40503

# Splines.
DIRECT, NATURAL, PARABOLIC = 0, 1, 2
SPLINE_KINDS = ('direct', 'natural', 'parabolic')
SPLINE_NODES = {2: (0, 2), 3: (-1, 0, 2), 5: (-2, Fraction(-3, 2), Fraction(-1, 2), Fraction(3, 2), 2)}
SPLINE_SIZES = (0, 1, 2, 3, 4, 5, 7, 8, 9)
SPLINE_LAYOUTS = ('inside', 'first', 'node', 'below', 'above', 'span')
SLOPES = {NATURAL: 2, PARABOLIC: -3}
HALF, SIXTEENTH = Fraction(1, 2), Fraction(1, 16)


def f32_bits(value):
    """The bit pattern of a rational that a float32 holds exactly."""
    value = Fraction(value)
    bits = struct.unpack('<I', struct.pack('<f', float(value)))[0]
    if Fraction(struct.unpack('<f', struct.pack('<I', bits))[0]) != value:
        raise ValueError(f'{value} is not a float32')
    return bits


def sort_pool():
    """Four segments of SEGMENT values: random, ascending, descending, and three values repeated."""
    rng = random.Random(53)
    eighth = Fraction(1, 8)
    pool = [rng.randint(-1000, 1000) * eighth for _ in range(SEGMENT)]
    pool += [(17 * k - 300) * eighth for k in range(SEGMENT)]
    pool += [(400 - 13 * k) * eighth for k in range(SEGMENT)]
    pool += [rng.choice((-12, 0, 18)) * eighth for _ in range(SEGMENT)]
    return pool


def sort_cases(pool):
    """Rows of (alg, direction, in place, n, input offset, expected). The offset depends on the size, direction
    and placement only, so every algorithm sorts the same inputs; the segment moves on by one from a size to the
    next, so each direction and placement meets each kind of input."""
    rows = []
    for alg in range(len(SORT_NAMES)):
        k = 0
        for n in SORT_SIZES:
            for direction in (ASCENDING, DESCENDING):
                for inplace in (0, 1):
                    xo = ((k + k // 4) % 4) * SEGMENT + (k * 5) % 7
                    k += 1
                    if xo + n > len(pool) or xo % SEGMENT + n > SEGMENT:
                        raise ValueError(f'sort case of {n} elements at {xo} leaves its segment')
                    expected = sorted(pool[xo:xo + n], reverse=direction == DESCENDING)
                    rows.append((alg, direction, inplace, n, xo, expected))
    return rows


def bitonic_large_input(n):
    """A permutation of 0..n-1: the image and the framework suite build the same one."""
    values = [(i * BITONIC_MULTIPLIER) % n for i in range(n)]
    if n * BITONIC_MULTIPLIER >= 2**32 or sorted(values) != list(range(n)):
        raise ValueError(f'{BITONIC_MULTIPLIER} does not permute 0..{n - 1} in 32 bits')
    return values


def spline_eval(x, y, b, c, d, queries):
    """arm_spline_f32's outputs: a query takes the first interval whose upper node is not below it, scanning
    forward only, and the last interval beyond the last node. Raises unless every product and partial sum, in
    any order, is a float32 and the result is not zero."""
    def poly(i, q):
        t = q - x[i]
        terms = (y[i], b[i] * t, c[i] * t * t, d[i] * t * t * t)
        for part in (t, t * t, t * t * t, b[i] * t, c[i] * t, c[i] * t * t, d[i] * t, d[i] * t * t, *terms):
            f32_bits(part)
        for subset in range(1, 16):
            f32_bits(sum(v for k, v in enumerate(terms) if subset >> k & 1))
        if sum(terms) == 0:
            raise ValueError('a spline output is zero, whose sign depends on the evaluation order')
        return sum(terms)

    out, k = [], 0
    for i in range(len(x) - 1):
        while k < len(queries) and queries[k] <= x[i + 1]:
            out.append(poly(i, queries[k]))
            k += 1
    return out + [poly(len(x) - 2, q) for q in queries[k:]]


def spline_queries(x, layout, n):
    """n ascending queries, multiples of 1/2: inside the nodes (the last one on the last node), in the first
    interval, all on the last node, all below the first node, all above the last one, or from below to above."""
    lo, hi = {'inside': (x[0], x[-1]), 'first': (x[0], x[1]), 'node': (x[-1], x[-1]), 'below': (x[0] - 1, x[0] - HALF),
              'above': (x[-1] + HALF, x[-1] + 1), 'span': (x[0] - 1, x[-1] + 1)}[layout]
    steps = int((hi - lo) / HALF)
    return [lo + HALF * (steps * j // max(n - 1, 1)) for j in range(n)]


def spline_instances():
    """[(kind, x, y, b, c, d)]: for each node set, hand-made cubics (DIRECT, the instance is filled in without
    arm_spline_init_f32) and collinear points whose coefficients arm_spline_init_f32 computes exactly."""
    rng = random.Random(71)
    instances = []
    for n, nodes in SPLINE_NODES.items():
        x = [Fraction(v) for v in nodes]
        if any(v % HALF for v in x) or any(b <= a for a, b in zip(x, x[1:])):
            raise ValueError(f'nodes {nodes} are not ascending multiples of 1/2')
        if any(b - a not in (HALF, 1, 2) for a, b in zip(x, x[1:])):
            raise ValueError(f'nodes {nodes} are not at power-of-two spacings')
        y = [(2 * rng.randint(-60, 60) + 1) * SIXTEENTH for _ in range(n)]
        b, c, d = ([Fraction(rng.randint(-3, 3)) for _ in range(n - 1)] for _ in range(3))
        instances.append((DIRECT, x, y, b, c, d))
        for kind in (NATURAL, PARABOLIC):
            if kind == PARABOLIC and n < 3:
                continue  # the parabolic runout system is singular for two nodes: 0/0 coefficients
            slope = Fraction(SLOPES[kind])
            line = [slope * v + 5 * SIXTEENTH for v in x]
            zero = [Fraction(0)] * (n - 1)
            instances.append((kind, x, line, [slope] * (n - 1), zero, zero))
    return instances


def spline_cases():
    """Rows of (instance index, layout index, queries, expected)."""
    rows = []
    for index, (_, x, y, b, c, d) in enumerate(spline_instances()):
        for li, layout in enumerate(SPLINE_LAYOUTS):
            for n in SPLINE_SIZES:
                if n == 0 and li != 0:
                    continue  # one zero-length case per instance: the layouts do not differ
                queries = spline_queries(x, layout, n)
                rows.append((index, li, queries, spline_eval(x, y, b, c, d, queries)))
    return rows


def header():
    """The generated header: one table of float32 bit patterns and the case rows that index it."""
    bits = []

    def put(values):
        start = len(bits)
        bits.extend(f32_bits(v) for v in values)
        return start

    pool = sort_pool()
    put(pool)
    sorts = [f'    {{{alg}, {direction}, {inplace}, {n}, {xo}, {put(expected)}}},'
             for alg, direction, inplace, n, xo, expected in sort_cases(pool)]
    instances = [f'    {{{kind}, {len(x)}, {put(x)}, {put(y)}, {put(b + c + d)}}},'
                 for kind, x, y, b, c, d in spline_instances()]
    splines = [f'    {{{index}, {layout}, {len(queries)}, {put(queries)}, {put(expected)}}},'
               for index, layout, queries, expected in spline_cases()]
    words = ',\n'.join('    ' + ', '.join(f'0x{v:08X}U' for v in bits[i:i + 8]) for i in range(0, len(bits), 8))
    names = ', '.join(f'"{name}"' for name in SPLINE_LAYOUTS)
    return (f'static const uint32_t SSB_BITS[{len(bits)}] = {{\n{words}\n}};\n'
            f'static const ssb_sort_case_t SSB_SORTS[{len(sorts)}] = {{\n' + '\n'.join(sorts) + '\n};\n'
            f'static const ssb_instance_t SSB_INSTANCES[{len(instances)}] = {{\n' + '\n'.join(instances) + '\n};\n'
            f'static const ssb_spline_case_t SSB_SPLINES[{len(splines)}] = {{\n' + '\n'.join(splines) + '\n};\n'
            f'static const char *const SSB_LAYOUTS[{len(SPLINE_LAYOUTS)}] = {{{names}}};\n'
            f'static const ssb_large_case_t SSB_BITONIC_LARGE[{len(BITONIC_LARGE)}] = {{'
            + ', '.join(f'{{{n}U, {direction}}}' for n, direction in BITONIC_LARGE) + '};\n'
            f'#define SSB_BITONIC_MULTIPLIER {BITONIC_MULTIPLIER}U\n')


def pass_line(image):
    """The line an image prints when every case passes: each row runs against both guard placements."""
    sorts = 2 * len(sort_cases(sort_pool())) + len(BITONIC_LARGE)
    return f'PASS: {2 * len(spline_cases())} spline and {sorts} sort bounds cases ({image})'


def control_verdict(kernel, log):
    """None when the log of an image built with the upstream kernel shows its documented failures, else why not."""
    lines = [line.strip() for line in log.splitlines()]
    if any(line.startswith('PASS:') for line in lines):
        return f'{Path(kernel).name}: the image reports PASS'
    for pattern in CONTROL_FAILURE[kernel]:
        if not any(re.fullmatch(pattern, line) for line in lines):
            return f'{Path(kernel).name}: no line matches {pattern!r}'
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
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='Upstream kernel replacing the checkout file of the same name (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    by_name = {Path(k).name: k for k in KERNELS}
    replacements = {}
    for source in args.source:
        if source.name not in by_name:
            parser.error(f'--source {source.name} is not among the kernels: {sorted(by_name)}')
        if not source.is_file():
            parser.error(f'--source file not found: {source}')
        if by_name[source.name] in replacements:
            parser.error(f'--source names {source.name} twice')
        replacements[by_name[source.name]] = source.resolve()
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    text = header()
    problems = []
    for image, cpu in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'spline_sort_cases.h').write_text(text)
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DSSB_IMAGE="{image}"']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in [build, here, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                        device / 'Include']:
            cflags += ['-I' + str(include.resolve())]

        def compile_one(source, stem):
            obj = build / (stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            return str(obj)

        objects = {s: compile_one(repo / 'Source' / s, Path(s).stem) for s in KERNELS + OTHERS}
        common = [compile_one(here / 'spline_sort_bounds.c', 'spline_sort_bounds'),
                  compile_one(here / 'corstone300_console.c', 'corstone300_console')]
        # The positive run links the checkout's kernels; a control links one image per replaced kernel.
        variants = [(None, objects)]
        if replacements:
            variants = [(k, {**objects, k: compile_one(path, 'upstream_' + Path(k).stem)})
                        for k, path in replacements.items()]
        for replaced, linked in variants:
            name = 'spline_sort_bounds' + ('_upstream_' + Path(replaced).stem if replaced else '')
            elf = build / (name + '.elf')
            subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *linked.values(), *common,
                            str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                            '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                            '-I' + str(device / 'Include'),
                            '-L' + str(args.platform_linker.resolve().parent),
                            '-T' + str(args.platform_linker.resolve()),
                            '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
            cmd = [str(model_exe), '-a', str(elf)]
            for setting in ['mps3_board.visualisation.disable-visualisation=1',
                            'mps3_board.uart0.out_file=-', 'mps3_board.uart0.unbuffered_output=1',
                            'mps3_board.uart0.shutdown_on_eot=1', 'mps3_board.uart0.shutdown_tag=EXITTHESIM']:
                cmd += ['-C', setting]
            for port in [0, 1, 2, 5]:
                cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
            try:
                result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
                log, status = result.stdout + result.stderr, result.returncode
            except subprocess.TimeoutExpired as exc:
                log = ''.join(part.decode(errors='replace') if isinstance(part, bytes) else part or ''
                              for part in (exc.stdout, exc.stderr)) + '\nthe model did not finish in 900 s\n'
                status = 1
            (build / (name + '.log')).write_text(log)
            print(log)
            # The UART shutdown path returns zero even when the test reports failure.
            if replaced:
                verdict = control_verdict(replaced, log)
                if verdict:
                    problems.append(f'{image}: {verdict}')
                else:
                    print(f'negative control failed as expected for {Path(replaced).name} ({image})')
            elif status or 'FAIL:' in log or pass_line(image) not in log:
                problems.append(f'{image}: expected {pass_line(image)!r}')
    for problem in problems:
        print(problem)
    if replacements and problems:
        print('negative control did not fail as expected')
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
