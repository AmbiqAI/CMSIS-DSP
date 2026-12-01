#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the matrix-product tail regression (arm_mat_mult_q31, arm_mat_mult_opt_q31, arm_mat_mult_q15,
arm_mat_mult_q7, the transposes arm_mat_trans_q31 and arm_mat_trans_q15 and the complex transposes
arm_mat_cmplx_trans_q31, _q15, _f32 and _f16) on Corstone-300 (M55).

A product case multiplies an A of rows x inner by a B of inner x cols; A, B and the scratch buffer of
inner x cols elements each end at an MPU guard (see mve_mat_mult_tail.c). A transpose case moves a source of
inner x cols elements (complex: pairs), which ends at the second guard, into a destination that ends at the
third. The inputs come from a generator the image and this file share; the expected outputs are computed here in
Python integers with the plain C paths' definition: the sum of the products shifted right by 31 and truncated
(q31), shifted right by 15 and saturated (q15), or accumulated in 32 bits, shifted right by 7 and saturated (q7).
A transpose moves its elements; the float ones are compared by their bits.

The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. Two
images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve); each must pass. Built
with Arm GNU, the scalar image leaves arm_mat_cmplx_trans_f16 out (see image_types).

For the negative control, pass unmodified upstream files through --source: a kernel replaces the checkout's file
of the same name, arm_helium_utils.h replaces the header in a copy of Include. The Helium image must then report
exactly the cases upstream_reads_past gives for what was replaced (control_verdict), and the scalar image must
still pass. The model leaves out a load whose value is never used, which a compiler removes from -O1 on.
"""
import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

MA = 'Source/MatrixFunctions/'
PRODUCTS = ('q31', 'opt_q31', 'q15', 'q7')
CMPLX_TRANSPOSES = ('cmplx_trans_q31', 'cmplx_trans_q15', 'cmplx_trans_f32', 'cmplx_trans_f16')
TRANSPOSES = ('trans_q31', 'trans_q15') + CMPLX_TRANSPOSES
TYPES = PRODUCTS + TRANSPOSES
NAME = {t: f'arm_mat_mult_{t}' for t in PRODUCTS} | {t: f'arm_mat_{t}' for t in TRANSPOSES}
KERNELS = [MA + f'arm_mat_mult_{t}.c' for t in PRODUCTS]
# The transposes: arm_mat_mult_opt_q31, _q15 and _q7 put the transpose of B into their scratch buffer.
SUPPORT = [MA + f'arm_mat_{t}.c' for t in ('trans_q31', 'trans_q15', 'trans_q7') + CMPLX_TRANSPOSES]
# The generic and the complex transposes of the 32-bit and 16-bit types.
HELIUM_UTILS = 'Include/arm_helium_utils.h'
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
ROWS = (1, 2, 3, 4, 5, 8)
INNER = tuple(range(1, 18))
COLS = (1, 2, 3, 4, 5)
LANES = {'q31': 4, 'opt_q31': 4, 'q15': 8, 'q7': 16, 'trans_q31': 4, 'trans_q15': 8, 'cmplx_trans_q31': 4,
         'cmplx_trans_q15': 8, 'cmplx_trans_f32': 4, 'cmplx_trans_f16': 8}
BITS = {t: 32 if n == 4 else 16 if n == 8 else 8 for t, n in LANES.items()}
# The matrices of a case, in guard order, as the image names them.
MATRICES = {t: ('pSrcA', 'pSrcB', 'pState') for t in PRODUCTS} | {t: (None, 'pSrc', 'pDst') for t in TRANSPOSES}


def image_types(image, is_clang):
    """The kernels an image runs. For a CPU with FP16 but without MVE, Arm GNU 14.3.1 loads and stores __fp16
    with vld1.16/vst1.16, Advanced SIMD instructions the Cortex-M55 does not have, so its scalar image faults in
    any float16 code; ATfE uses vldr.16/vstr.16."""
    return TYPES if image == 'helium' or is_clang else tuple(t for t in TYPES if t != 'cmplx_trans_f16')


def plan(kinds=TYPES):
    """The cases of the given kernels: (kernel index, rows, inner, cols). A transpose has one row and moves
    inner x cols elements."""
    cases = []
    for k, kind in enumerate(TYPES):
        if kind not in kinds:
            continue
        for rows in (ROWS if kind in PRODUCTS else (1,)):
            for inner in INNER:
                for cols in COLS:
                    cases.append((k, rows, inner, cols))
    return cases


def xorshift(state):
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state


def element(kind, word):
    """The input a generator word stands for. The 32-bit integers are multiples of 16 below 2^27 in magnitude: no
    sum of products wraps, and the upstream q31 kernels, which round each product away at 2^-8, are exact too.
    A float is given by its bits: a value of either sign from 0.5 up to 1."""
    if kind == 'cmplx_trans_f32':
        return 0x3F000000 | (word & 0x807FFFFF)
    if kind == 'cmplx_trans_f16':
        return 0x3800 | ((word >> 16) & 0x83FF)
    if BITS[kind] == 32:
        return (((word >> 8) ^ 0x800000) - 0x800000) * 16
    if BITS[kind] == 16:
        return ((word >> 16) ^ 0x8000) - 0x8000
    return ((word >> 24) ^ 0x80) - 0x80


def inputs(kind, rows, inner, cols):
    """(A, B) of a case, A first from one generator stream. A transpose has no A; a complex one has
    interleaved pairs."""
    count_a = rows * inner if kind in PRODUCTS else 0
    state = 0x9E3779B9 ^ (TYPES.index(kind) << 24 | rows << 16 | inner << 8 | cols)
    values = []
    for _ in range(count_a + inner * cols * (2 if kind in CMPLX_TRANSPOSES else 1)):
        state = xorshift(state)
        values.append(element(kind, state))
    return values[:count_a], values[count_a:]


def clip(value, bits):
    return max(-2**(bits - 1), min(2**(bits - 1) - 1, value))


def wrap(value, bits):
    return (value + 2**(bits - 1)) % 2**bits - 2**(bits - 1)


def product(kind, a, b, rows, inner, cols):
    """A x B with the plain C path's arithmetic, as signed integers."""
    out = []
    for i in range(rows):
        for o in range(cols):
            total = sum(a[i * inner + j] * b[j * cols + o] for j in range(inner))
            if kind == 'q7':
                out.append(clip(wrap(total, 32) >> 7, 8))
            elif kind == 'q15':
                out.append(clip(wrap(total, 64) >> 15, 16))
            else:
                out.append(wrap(wrap(total, 64) >> 31, 32))
    return out


def transpose(b, inner, cols, width=1):
    """The transpose of inner x cols elements of `width` values each (2: complex)."""
    return [b[(j * cols + o) * width + part] for o in range(cols) for j in range(inner) for part in range(width)]


def expected(kind, rows, inner, cols):
    """The expected outputs of a case as unsigned words of the element's width."""
    a, b = inputs(kind, rows, inner, cols)
    if kind in PRODUCTS:
        out = product(kind, a, b, rows, inner, cols)
    else:
        out = transpose(b, inner, cols, 2 if kind in CMPLX_TRANSPOSES else 1)
    return [v & (2**BITS[kind] - 1) for v in out]


def is_special(kind, rows, inner, cols):
    """The square products the Helium kernels compute with routines of their own: 1x1 to 4x4, q7 from 2x2."""
    return rows == inner == cols and (2 if kind == 'q7' else 1) <= rows <= 4


def upstream_transpose_reads_past(kind, inner, cols):
    """Whether the upstream Helium transpose of an inner x cols matrix reads past it: the generic routine gathers
    a whole vector of a column for its last partial block. The 2x2 to 4x4 routines (16-bit: 1x1 too) do not.
    The complex transposes, which have no such routines, gather a column two (16-bit: four) rows at a time."""
    lanes = LANES[kind]
    if kind in CMPLX_TRANSPOSES:
        return inner % (lanes // 2) != 0
    if inner == cols and (1 if lanes == 8 else 2) <= inner <= 4:
        return False
    return inner % lanes != 0


def _row_pair_loads(lanes, rows, inner, cols):
    """The vector loads of the upstream arm_mat_mult_opt_q31, _q15 and _q7 general path as (matrix, first
    element): 'A', or 'S' for the transpose of B in the scratch buffer. Each takes `lanes` elements."""
    tail, full = inner % lanes, inner - inner % lanes
    blocks = range(0, full, lanes)
    loads = []
    for i in range(0, rows - 1, 2):
        for j in range(0, cols - 1, 2):
            loads.append(('A', i * inner))
            for m in blocks:
                loads += [('S', j * inner + m), ('A', (i + 1) * inner + m), ('S', (j + 1) * inner + m),
                          ('A', i * inner + m + lanes)]
            if tail:
                loads += [('S', j * inner + full), ('A', (i + 1) * inner + full), ('S', (j + 1) * inner + full)]
    if cols % 2:
        for i in range(rows - rows % 2):
            loads += [(m, s + n) for n in (*blocks, *((full,) if tail else ()))
                      for m, s in (('A', i * inner), ('S', (cols - 1) * inner))]
    if rows % 2:
        for j in range(cols):
            loads += [(m, s + n) for n in (*blocks, *((full,) if tail else ()))
                      for m, s in (('A', (rows - 1) * inner), ('S', j * inner))]
    return loads


def upstream_reads_past(kind, rows, inner, cols, replaced=TYPES + ('helium_utils',)):
    """The matrices whose end the Helium image reads past for the case when the kernels in `replaced` (and, for
    'helium_utils', the transposes) are the upstream ones: a set of 'A', 'B' (the source of a transpose) and 'S'
    (the scratch buffer; the destination of a transpose is never run past).

    arm_mat_mult_q31 loads a row of A four values at a time, the last partial block included, and so do its 2x2
    and 3x3 routines. arm_mat_mult_opt_q31, _q15 and _q7 multiply rows of A by rows of the transpose of B in the
    scratch buffer, a whole vector at a time, and load the first vector of a row before the loop; their 2x2 to
    4x4 routines load a whole vector per row of A. B itself is read past by the 32-bit and 16-bit transposes."""
    lanes, past = LANES[kind], set()
    transpose_of = {'opt_q31': 'trans_q31', 'q15': 'trans_q15'}.get(kind, kind if kind in TRANSPOSES else None)
    if kind in PRODUCTS and is_special(kind, rows, inner, cols):
        return {'A'} if kind in replaced and rows > 1 and (rows - 1) * inner + lanes > rows * inner else set()
    if ('helium_utils' in replaced and transpose_of
            and upstream_transpose_reads_past(transpose_of, inner, cols)):
        past.add('B')
    if kind in TRANSPOSES:
        return past
    if kind not in replaced:
        return past
    if kind == 'q31':
        return past | ({'A'} if inner % lanes else set())
    size = {'A': rows * inner, 'S': inner * cols}
    return past | {matrix for matrix, first in _row_pair_loads(lanes, rows, inner, cols)
                   if first + lanes > size[matrix]}


def header(cases):
    """The generated header: the shape bounds, the cases (kernel indices as in TYPES) and the pool of expected
    words."""
    rows, pool = [], []
    for k, r, i, c in cases:
        rows.append(f'    {{{k}, {r}, {i}, {c}, {len(pool)}}},')
        pool += expected(TYPES[k], r, i, c)
    words = [', '.join(f'0x{w:08X}u' for w in pool[n:n + 8]) for n in range(0, len(pool), 8)]
    return (f'#define TAIL_MAX_ROWS {max(ROWS)}u\n#define TAIL_MAX_INNER {max(INNER)}u\n'
            f'#define TAIL_MAX_COLS {max(COLS)}u\n#define TAIL_CASE_COUNT {len(rows)}u\n'
            f'static const tail_case_t TAIL_CASES[{len(rows)}] = {{\n' + '\n'.join(rows) + '\n};\n'
            f'static const uint32_t TAIL_EXPECTED[{len(pool)}] = {{\n    ' + ',\n    '.join(words) + '\n};\n')


def pass_line(cases, image):
    return f'PASS: {len(cases)} matrix-product tail cases ({image})'


def passed(log, returncode, cases, image):
    lines = [line.strip() for line in log.splitlines()]
    return returncode == 0 and 'FAIL:' not in log and pass_line(cases, image) in lines


FIRST_CASE = re.compile(r'FAIL: arm_mat_\w+ \d+x\d+x\d+: (reads past p\w+, address 0x[0-9a-f]+, pc 0x[0-9a-f]+'
                        r'|element \d+ is 0x[0-9a-f]+, expected 0x[0-9a-f]+)')


def control_verdict(log, cases, replaced):
    """Why a Helium image's log is not that of the upstream files in replaced (type names and 'helium_utils'), or
    None when it is."""
    lines = [line.strip() for line in log.splitlines()]
    if any(line.startswith('PASS:') for line in lines):
        return 'the image reported PASS'
    expected_lines = set()
    for kind in TYPES:
        mine = [(r, i, c) for k, r, i, c in cases if TYPES[k] == kind]
        if not mine:
            continue
        for letter, matrix in zip('ABS', MATRICES[kind]):
            count = len([c for c in mine if letter in upstream_reads_past(kind, *c, replaced)])
            if count:
                expected_lines.add(f'FAIL: {NAME[kind]} {count} of {len(mine)} cases read past {matrix}')
    if not expected_lines:
        return 'nothing that was replaced reads past a matrix'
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
                        help='Upstream arm_mat_mult_<type>.c or arm_helium_utils.h replacing the checkout file of '
                             'the same name (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(s).name for s in KERNELS + [HELIUM_UTILS]}
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    if replacements and args.opt == 'O0':
        parser.error('the negative control needs -O1 or more (see upstream_reads_past)')
    replaced = tuple(t for t, s in zip(PRODUCTS, KERNELS) if Path(s).name in replacements)
    include = repo / 'Include'
    if Path(HELIUM_UTILS).name in replacements:
        replaced += ('helium_utils',)
        include = args.build_dir.resolve() / 'Include'
        shutil.copytree(repo / 'Include', include, dirs_exist_ok=True)
        shutil.copyfile(replacements[Path(HELIUM_UTILS).name], include / Path(HELIUM_UTILS).name)
    sources = [replacements.get(Path(s).name, repo / s) for s in KERNELS] + [repo / s for s in SUPPORT]
    sources += [here / 'mve_mat_mult_tail.c', here / 'corstone300_console.c']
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
        (build / 'mat_mult_tail_cases.h').write_text(header(cases))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DTAIL_IMAGE="{image}"', f'-DTAIL_EXPECT_HELIUM={int(image == "helium")}',
                  f'-DTAIL_EXPECT_F16={int("cmplx_trans_f16" in kinds)}']
        if 'cmplx_trans_f16' not in kinds:
            cflags += ['-DDISABLEFLOAT16']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for directory in [build, include, repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include']:
            cflags += ['-I' + str(directory.resolve())]
        objects = []
        for source in sources:
            if source.stem.endswith('_f16') and 'cmplx_trans_f16' not in kinds:
                continue
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_mat_mult_tail.elf'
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
        # load no vectors, so a control's scalar image passes.
        if image == 'helium' and replaced:
            verdict = control_verdict(log, cases, replaced)
            if verdict:
                print(f'negative control did not fail as expected ({image}): {verdict}')
                raise SystemExit(1)
            print(f'negative control failed as expected ({image}) for ' + ', '.join(sorted(replacements)))
        elif not passed(log, result.returncode, cases, image):
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
