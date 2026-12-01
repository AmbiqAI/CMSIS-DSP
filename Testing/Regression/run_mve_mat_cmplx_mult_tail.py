#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the complex matrix-product tail regression (arm_mat_cmplx_mult_f32, arm_mat_cmplx_mult_f16,
arm_mat_cmplx_mult_q31, arm_mat_cmplx_mult_q15) on Corstone-300 (M55).

Every case multiplies an A of rows x inner by a B of inner x cols, each ending at an MPU guard (see
mve_mat_cmplx_mult_tail.c): rows and inner from 1 to 9, cols from 1 to 4. The inputs come from a generator the
image and this file share; the expected outputs are computed here, exactly. The fixed-point ones are the plain C
definition in Python integers: the 64-bit sum of the products shifted right by 31 (q31) or 15 (q15) and
saturated. The float inputs are small multiples of 1/4, so every product and every partial sum is exact in
float32 and float16 in any order and the outputs must have the expected bits (a zero of either sign).

The float kernels also run each shape with an infinity or a NaN in the first element of every second row of A.
Such a row's outputs have the class IEEE 754 gives them in any order of summation (NaN, or an infinity of one
sign); the rows between them must keep their finite values.

The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. Two
images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve); each must pass. Built
with Arm GNU, the scalar image leaves the f16 kernel out (see image_types).

For the negative control, pass unmodified upstream kernels through --source; each replaces the checkout's file of
the same name. The Helium image must then report exactly the cases upstream_reads_past and upstream_leaks give
for the replaced kernels (control_verdict), and the scalar image must still pass.
"""
import argparse
import math
import os
import re
import struct
import subprocess
from pathlib import Path

MA = 'Source/MatrixFunctions/'
TYPES = ('f32', 'f16', 'q31', 'q15')
FLOAT_TYPES = TYPES[:2]
KERNELS = [MA + f'arm_mat_cmplx_mult_{t}.c' for t in TYPES]
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
ROWS = tuple(range(1, 10))
INNER = tuple(range(1, 10))
COLS = (1, 2, 3, 4)
# 'finite', then an infinity (in the real part) or a NaN (in the imaginary part) in the first element of the odd
# rows of A, or of its even rows from the third on.
VARIANTS = ('finite', 'inf-odd', 'nan-odd', 'inf-even', 'nan-even')
NAN_BITS = {'f32': 0x7FC00000, 'f16': 0x7E00}
INF_BITS = {'f32': 0x7F800000, 'f16': 0x7C00}
SIGN_BIT = {'f32': 0x80000000, 'f16': 0x8000}
PACK = {'f32': '<f', 'f16': '<e'}
UNPACK = {'f32': '<I', 'f16': '<H'}
SHIFT = {'q31': 31, 'q15': 15}


def image_types(image, is_clang):
    """The kernels an image runs. For a CPU with FP16 but without MVE, Arm GNU 14.3.1 loads and stores __fp16
    with vld1.16/vst1.16, Advanced SIMD instructions the Cortex-M55 does not have, so its scalar image faults in
    any float16 code; ATfE uses vldr.16/vstr.16."""
    return TYPES if image == 'helium' or is_clang else tuple(t for t in TYPES if t != 'f16')


def poisoned_rows(rows, variant):
    """The rows of A whose first element the variant makes non-finite."""
    if variant == 'finite':
        return ()
    parity = 1 if variant.endswith('-odd') else 0
    return tuple(k for k in range(1, rows) if k % 2 == parity)


def plan(kinds=TYPES):
    """The cases of the given kernels: (kernel index, rows, inner, cols, variant index)."""
    cases = []
    for k, kind in enumerate(TYPES):
        if kind not in kinds:
            continue
        for rows in ROWS:
            for inner in INNER:
                for cols in COLS:
                    for v, variant in enumerate(VARIANTS):
                        if v == 0 or (kind in FLOAT_TYPES and poisoned_rows(rows, variant)):
                            cases.append((k, rows, inner, cols, v))
    return cases


def xorshift(state):
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state


def element(kind, word):
    """The input a generator word stands for: an integer, for the float kernels in quarters."""
    if kind in FLOAT_TYPES:
        return word % 15 - 7
    if kind == 'q31':
        return ((word >> 4) ^ 0x08000000) - 0x08000000
    return ((word >> 16) ^ 0x8000) - 0x8000


def inputs(kind, rows, inner, cols):
    """(A, B) of a shape as interleaved integers, A first from one generator stream."""
    state = 0x9E3779B9 ^ (TYPES.index(kind) << 24 | rows << 16 | inner << 8 | cols)
    values = []
    for _ in range(2 * rows * inner + 2 * inner * cols):
        state = xorshift(state)
        values.append(element(kind, state))
    return values[:2 * rows * inner], values[2 * rows * inner:]


def float_inputs(kind, rows, inner, cols, variant):
    """(A, B) of a float case as Python floats, with the variant's non-finite elements."""
    a, b = ([v / 4.0 for v in m] for m in inputs(kind, rows, inner, cols))
    for k in poisoned_rows(rows, variant):
        if variant.startswith('inf'):
            a[2 * k * inner] = -math.inf if k & 2 else math.inf
        else:
            a[2 * k * inner + 1] = math.nan
    return a, b


def float_bits(kind, value):
    """The expected word of a float output: its bits, the canonical quiet NaN for any NaN, +0 for a zero."""
    if math.isnan(value):
        return NAN_BITS[kind]
    if value == 0:
        return 0
    packed = struct.pack(PACK[kind], value)
    if struct.unpack(PACK[kind], packed)[0] != value:
        raise ValueError(f'{value} is not exact in {kind}')
    return struct.unpack(UNPACK[kind], packed)[0]


def clip(value, bits):
    return max(-2**(bits - 1), min(2**(bits - 1) - 1, value))


def wrap64(value):
    return (value + 2**63) % 2**64 - 2**63


def product(kind, a, b, rows, inner, cols):
    """The outputs of A x B as words: float bits (see float_bits), or the fixed-point values as unsigned."""
    out = []
    for i in range(rows):
        for o in range(cols):
            re = im = 0
            for j in range(inner):
                ar, ai = a[2 * (i * inner + j)], a[2 * (i * inner + j) + 1]
                br, bi = b[2 * (j * cols + o)], b[2 * (j * cols + o) + 1]
                # A sum with a NaN term, or with infinities of both signs, is NaN in any order; with
                # infinities of one sign it is that infinity. The finite sums are exact.
                re += ar * br - ai * bi
                im += ar * bi + ai * br
            if kind in FLOAT_TYPES:
                out += [float_bits(kind, re), float_bits(kind, im)]
            else:
                bits = SHIFT[kind] + 1
                out += [clip(wrap64(v) >> SHIFT[kind], bits) & (2**bits - 1) for v in (re, im)]
    return out


def expected(kind, rows, inner, cols, variant='finite'):
    """The expected outputs of a case (see product)."""
    if kind in FLOAT_TYPES:
        a, b = float_inputs(kind, rows, inner, cols, variant)
    else:
        a, b = inputs(kind, rows, inner, cols)
    return product(kind, a, b, rows, inner, cols)


def is_special(rows, inner, cols):
    """The 1x1 to 4x4 products, which the Helium f32, f16 and q31 kernels compute with routines of their own."""
    return rows == inner == cols and rows <= 4


def upstream_reads_past(kind, rows, inner, cols):
    """The matrix whose end the upstream Helium kernel reads past for the shape ('A' or 'B'), or None.

    f32 and q31 load a row of A four values at a time and f16 eight, the last partial block included; the f32
    and f16 3x3 routines do the same, the q31 one predicates its load. q15 predicates A but gathers four rows of
    B for the last partial block."""
    if kind == 'q15':
        return 'B' if inner % 4 else None
    if is_special(rows, inner, cols):
        return 'A' if inner == 3 and kind != 'q31' else None
    lanes = 4 if kind == 'f16' else 2
    return 'A' if inner % lanes else None


def upstream_leaks(kind, rows, inner, cols, variant):
    """Whether the upstream Helium kernel gives the case a wrong output: the values read past a row of A are
    multiplied by zeroed lanes of B, which makes NaN of the next row's infinity or NaN."""
    return (kind in FLOAT_TYPES and bool(poisoned_rows(rows, variant))
            and upstream_reads_past(kind, rows, inner, cols) == 'A')


def header(cases):
    """The generated header: the shape bounds, the cases and the pool of expected words."""
    rows, pool = [], []
    for k, r, i, c, v in cases:
        rows.append(f'    {{{k}, {r}, {i}, {c}, {v}, {len(pool)}}},')
        pool += expected(TYPES[k], r, i, c, VARIANTS[v])
    words = [', '.join(f'0x{w:08X}u' for w in pool[n:n + 8]) for n in range(0, len(pool), 8)]
    return (f'#define TAIL_MAX_ROWS {max(ROWS)}u\n#define TAIL_MAX_INNER {max(INNER)}u\n'
            f'#define TAIL_MAX_COLS {max(COLS)}u\n#define TAIL_CASE_COUNT {len(rows)}u\n'
            f'static const tail_case_t TAIL_CASES[{len(rows)}] = {{\n' + '\n'.join(rows) + '\n};\n'
            f'static const uint32_t TAIL_EXPECTED[{len(pool)}] = {{\n    ' + ',\n    '.join(words) + '\n};\n')


def pass_line(cases, image):
    return f'PASS: {len(cases)} complex matrix-product tail cases ({image})'


def passed(log, returncode, cases, image):
    lines = [line.strip() for line in log.splitlines()]
    return returncode == 0 and 'FAIL:' not in log and pass_line(cases, image) in lines


FIRST_CASE = re.compile(r'FAIL: arm_mat_cmplx_mult_\w+ \d+x\d+x\d+ [\w-]+: (reads past pSrc[AB], address 0x[0-9a-f]+, '
                        r'pc 0x[0-9a-f]+|element \d+ is 0x[0-9a-f]+, expected 0x[0-9a-f]+)')


def control_verdict(log, cases, replaced):
    """Why a Helium image's log is not that of the upstream kernels in replaced (type names), or None when it is.

    cases are the image's cases; a replaced kernel the image does not run is ignored."""
    lines = [line.strip() for line in log.splitlines()]
    if any(line.startswith('PASS:') for line in lines):
        return 'the image reported PASS'
    expected_lines = set()
    for kind in sorted(set(replaced)):
        mine = [(TYPES[k], r, i, c, VARIANTS[v]) for k, r, i, c, v in cases if TYPES[k] == kind]
        if not mine:
            continue
        name = f'arm_mat_cmplx_mult_{kind}'
        for matrix in 'AB':
            count = len([c for c in mine if upstream_reads_past(*c[:4]) == matrix])
            if count:
                expected_lines.add(f'FAIL: {name} {count} of {len(mine)} cases read past pSrc{matrix}')
        leaks = len([c for c in mine if upstream_leaks(*c)])
        if leaks:
            expected_lines.add(f'FAIL: {name} {leaks} of {len(mine)} cases give a wrong output or status')
    if not expected_lines:
        return 'the image runs none of the replaced kernels'
    summaries = {line for line in lines if line.startswith('FAIL:') and not FIRST_CASE.fullmatch(line)}
    if summaries != expected_lines:
        return f'FAIL summaries are {sorted(summaries)}, expected {sorted(expected_lines)}'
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
                        help='Upstream arm_mat_cmplx_mult_<type>.c replacing the checkout file of the same name '
                             '(negative control)')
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
    replaced = [t for t, s in zip(TYPES, KERNELS) if Path(s).name in replacements]
    sources = [replacements.get(Path(s).name, repo / s) for s in KERNELS]
    sources += [here / 'mve_mat_cmplx_mult_tail.c', here / 'corstone300_console.c']
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    failed = False
    for image, cpu in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        kinds = image_types(image, is_clang)
        cases = plan(kinds)
        (build / 'mat_cmplx_tail_cases.h').write_text(header(cases))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DTAIL_IMAGE="{image}"', f'-DTAIL_EXPECT_HELIUM={int(image == "helium")}',
                  f'-DTAIL_EXPECT_F16={int("f16" in kinds)}']
        if 'f16' not in kinds:
            cflags += ['-DDISABLEFLOAT16']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in [build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                        device / 'Include']:
            cflags += ['-I' + str(include.resolve())]
        objects = []
        for source in sources:
            if source.stem.endswith('_f16') and 'f16' not in kinds:
                continue
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_mat_cmplx_mult_tail.elf'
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log, flush=True)
        # The UART shutdown path returns zero even when the test reports failure. The upstream scalar paths
        # have no tail to load, so a control's scalar image passes.
        if image == 'helium' and set(replaced) & set(kinds):
            verdict = control_verdict(log, cases, replaced)
            if verdict:
                print(f'negative control did not fail as expected ({image}): {verdict}')
                raise SystemExit(1)
            print(f'negative control failed as expected ({image}) for '
                  + ', '.join(f'arm_mat_cmplx_mult_{t}' for t in replaced if t in kinds))
        elif not passed(log, result.returncode, cases, image):
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
