#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the fixed-point RFFT input-bound regression (arm_rfft_q31, arm_rfft_q15 and their split stages
arm_split_rfft_q31/_q15 and arm_split_rifft_q31/_q15) on Corstone-300 (M55).

A case runs one transform with its input and its output each ending at an MPU guard (see
mve_rfft_input_bound.c): fftLen elements in and the documented output for the forward transform, fftLen + 2 in
and fftLen out for the inverse. The cases are every length from 32 to 8192, forward and inverse, on an instance
from the initializer of that length (compact tables) and from the generic initializer (master tables).

arm_rfft_q31 and arm_rfft_q15 must give, bit for bit, what the same call gives on buffers with room around them.
The Helium image also calls the split stages on their own; their expected outputs are computed here in Python
integers from the coefficient tables of Source/CommonTables/arm_common_tables.c, with the arithmetic of the
Helium kernels (split_forward, split_inverse). The inputs come from a generator the image and this file share.

The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. Two
images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve); each must pass.

For the negative control, pass unmodified upstream copies of arm_rfft_q31.c and arm_rfft_q15.c through --source;
each replaces the checkout's file of the same name. The Helium image must then report every forward case of a
replaced kernel as touching two elements past pSrc without writing them, and as wrong outputs only those of the
inverse split stages that negate a saturated -1 (control_verdict);
the scalar image must still pass.
"""
import argparse
import importlib.util
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# The generator of the compact tables, which reads the master tables.
GENERATOR = REPO / 'Scripts/genFixedRFFTTwiddleCoefs.py'
S = 'Source/'
BM, CT, TR = S + 'BasicMathFunctions/', S + 'CommonTables/', S + 'TransformFunctions/'
TYPES = ('q31', 'q15')
BITS = {'q31': 32, 'q15': 16}
LENGTHS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
MASTER_LENGTH = 8192
DIRECTIONS = ('forward', 'inverse')
INITS = ('sized', 'generic')
# The functions a case calls, in the order of the image's enum: (name, type, direction or None for both).
FUNCTIONS = (('arm_rfft_q31', 'q31', None), ('arm_rfft_q15', 'q15', None),
             ('arm_split_rfft_q31', 'q31', 'forward'), ('arm_split_rifft_q31', 'q31', 'inverse'),
             ('arm_split_rfft_q15', 'q15', 'forward'), ('arm_split_rifft_q15', 'q15', 'inverse'))
SPLIT = tuple(f for f, (_, _, direction) in enumerate(FUNCTIONS) if direction)
KERNELS = [TR + f'arm_rfft_{t}.c' for t in TYPES]
LIBRARY = (
    [TR + f'arm_rfft_init_{t}.c' for t in TYPES]
    + [TR + f'RFFTFixedTables/arm_rfft_init_{n}_{t}.c' for t in TYPES for n in LENGTHS]
    + [TR + f'arm_cfft_{k}{t}.c' for t in TYPES for k in ('', 'init_', 'radix4_')]
    + [TR + 'arm_bitreversal2.c', TR + 'arm_transform_buffer_sizes.c']
    + [CT + f for f in ('arm_common_tables.c', 'arm_const_structs.c', 'arm_mve_tables.c')]
    + [BM + 'arm_shift_q31.c', BM + 'arm_shift_q15.c']
)
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
# Elements past pSrc the upstream Helium forward transform reads: the last vector of its split stage.
UPSTREAM_REACH = 2


def image_functions(image):
    """The functions an image runs. The expected outputs of the split stages are the Helium arithmetic's, so only
    the Helium image calls them on their own."""
    return tuple(range(len(FUNCTIONS))) if image == 'helium' else tuple(f for f in range(len(FUNCTIONS))
                                                                        if f not in SPLIT)


def plan(functions=tuple(range(len(FUNCTIONS)))):
    """The cases of the given functions: (function, fftLen, inverse, generic)."""
    cases = []
    for f in functions:
        direction = FUNCTIONS[f][2]
        for n in LENGTHS:
            for inverse in (0, 1):
                if direction and DIRECTIONS[inverse] != direction:
                    continue
                cases += [(f, n, inverse, generic) for generic in (0, 1)]
    return cases


def input_length(n, inverse):
    """Elements of pSrc: the transform length, and the "RIFFT Input Buffer Size" of transformbuffers.md."""
    return n + 2 if inverse else n


def output_length(n, inverse, image):
    """Elements of pDst: the "RFFT Output Buffer Size" of transformbuffers.md, and fftLen real samples."""
    if inverse:
        return n
    return n + 2 if image == 'helium' else 2 * n


def xorshift(state):
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state


def element(kind, word, inverse):
    """The input a generator word stands for: the full range, but a forward q31 has a magnitude below 2^30, so
    that the sum and the difference of the first two, which the split stage halves, fit 32 bits."""
    if kind == 'q15':
        return (word >> 16) - 2**15
    return word - 2**31 if inverse else (word >> 1) - 2**30


def inputs(function, n, inverse):
    """The input of a case. It does not depend on the initializer."""
    kind = FUNCTIONS[function][1]
    state = 0x9E3779B9 ^ (function << 24 | inverse << 20 | n)
    values = []
    for _ in range(input_length(n, inverse)):
        state = xorshift(state)
        values.append(element(kind, state, inverse))
    return values


def master_tables(kind):
    """realCoefA and realCoefB of the type as signed integers: the 8192 coefficients of the master tables, of
    which a transform of length n uses every (8192 / n)th pair."""
    spec = importlib.util.spec_from_file_location('genFixedRFFTTwiddleCoefs', GENERATOR)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    bits, name = BITS[kind], kind.upper()
    tables = []
    for letter in 'AB':
        values = [int(v, 16) for v in generator.read_master(f'realCoef{letter}{name}', f'{kind}_t')]
        if len(values) != MASTER_LENGTH or max(values) >= 2**bits:
            raise RuntimeError(f'realCoef{letter}{name} is not {MASTER_LENGTH} {bits}-bit values')
        tables.append([v - 2**bits if v >= 2**(bits - 1) else v for v in values])
    return tuple(tables)


def sat(value, bits):
    return max(-2**(bits - 1), min(2**(bits - 1) - 1, value))


def wrap(value, bits):
    return (value + 2**(bits - 1)) % 2**bits - 2**(bits - 1)


def cmplx_mult(a, b, bits):
    """MVE_CMPLX_MULT_FX_AxB: a x b from vqdmlsdhq (real) and vqdmladhxq (imaginary), each the doubled sum of
    two products, its high half, saturated."""
    return (sat((2 * (a[0] * b[0] - a[1] * b[1])) >> bits, bits), sat((2 * (a[0] * b[1] + a[1] * b[0])) >> bits, bits))


def cmplx_mult_conj(a, b, bits):
    """MVE_CMPLX_MULT_FX_AxConjB: a x conj(b) from vqdmladhq (real) and vqdmlsdhxq (imaginary)."""
    return (sat((2 * (a[0] * b[0] + a[1] * b[1])) >> bits, bits), sat((2 * (a[1] * b[0] - a[0] * b[1])) >> bits, bits))


def _pair(values, index):
    return values[2 * index], values[2 * index + 1]


def split_forward(x, table_a, table_b, bits):
    """The Helium arm_split_rfft_q31/_q15 on the half-length complex transform x of len(x) / 2 bins: the
    len(x) + 2 outputs, bins 0 to len(x) / 2. Bin i is the halved sum (vhaddq) of x[i] x A[i] and
    B[i] x conj(x[len(x) / 2 - i])."""
    half = len(x) // 2
    step = len(table_a) // len(x)
    out = [wrap((x[0] + x[1]) >> 1, bits), 0]
    for i in range(1, half):
        p = cmplx_mult(_pair(x, i), _pair(table_a, i * step), bits)
        q = cmplx_mult_conj(_pair(table_b, i * step), _pair(x, half - i), bits)
        out += [(p[0] + q[0]) >> 1, (p[1] + q[1]) >> 1]
    return out + [wrap((x[0] - x[1]) >> 1, bits), 0]


def split_inverse(x, table_a, table_b, bits, upstream=False):
    """The Helium arm_split_rifft_q31/_q15 on the len(x) - 2 real and imaginary parts of bins 0 to
    (len(x) - 2) / 2: the len(x) - 2 inputs of the half-length complex inverse transform. Bin i is the halved sum
    of x[i] x conj(A[i]) and the conjugate of x[half - i] x B[i]. The upstream kernels multiply the imaginary part
    of the second product by -1, which leaves a saturated -1 as it is."""
    n = len(x) - 2
    half = n // 2
    step = len(table_a) // n
    out = []
    for i in range(half):
        p = cmplx_mult_conj(_pair(x, i), _pair(table_a, i * step), bits)
        q = cmplx_mult(_pair(x, half - i), _pair(table_b, i * step), bits)
        out += [(p[0] + q[0]) >> 1, (p[1] + (wrap(-q[1], bits) if upstream else -q[1])) >> 1]
    return out


def expected(function, n, inverse, tables):
    """The outputs of a split-stage case as unsigned words of the element's width."""
    kind = FUNCTIONS[function][1]
    bits = BITS[kind]
    model = split_inverse if inverse else split_forward
    return [v & (2**bits - 1) for v in model(inputs(function, n, inverse), *tables[kind], bits)]


def header(cases, tables=None):
    """The generated header: the cases and the pool of the split stages' expected words. The two initializers of
    a length give the same coefficients, so their cases share the words."""
    rows, pool, offsets = [], [], {}
    for f, n, inverse, generic in cases:
        offset = 0
        if f in SPLIT:
            if (f, n) not in offsets:
                offsets[(f, n)] = len(pool)
                pool += expected(f, n, inverse, tables)
            offset = offsets[(f, n)]
        rows.append(f'    {{{f}, {inverse}, {generic}, {n}, {offset}}},')
    pool = pool or [0]
    words = [', '.join(f'0x{w:08X}u' for w in pool[i:i + 8]) for i in range(0, len(pool), 8)]
    return (f'#define BOUND_MAX_N {max(LENGTHS)}u\n#define BOUND_CASE_COUNT {len(rows)}u\n'
            f'static const bound_case_t BOUND_CASES[{len(rows)}] = {{\n' + '\n'.join(rows) + '\n};\n'
            f'static const uint32_t BOUND_EXPECTED[{len(pool)}] = {{\n    ' + ',\n    '.join(words) + '\n};\n')


def pass_line(cases, image):
    return f'PASS: {len(cases)} fixed-point RFFT input-bound cases ({image})'


def passed(log, returncode, cases, image):
    lines = [line.strip() for line in log.splitlines()]
    return returncode == 0 and 'FAIL:' not in log and pass_line(cases, image) in lines


FIRST_CASE = re.compile(r'FAIL: arm_\w+ fftLen=\d+ (forward|inverse) (sized|generic): touches \d+ elements past '
                        r'pSrc \(\d+ written\), address 0x[0-9a-f]+, pc 0x[0-9a-f]+'
                        r'|FAIL: arm_split_rifft_q\d+ fftLen=\d+ inverse (sized|generic): pDst is wrong '
                        r'\(element \d+ is 0x[0-9a-f]+, expected 0x[0-9a-f]+\)')


def upstream_reach(function, inverse, replaced):
    """Elements past pSrc the Helium image touches in a case when the kernels of the types in `replaced` are the
    upstream ones: arm_split_rfft_q31 and arm_split_rfft_q15 load whole vectors from pSrc[2] on, and the last
    one holds a single bin."""
    return UPSTREAM_REACH if FUNCTIONS[function][1] in replaced and not inverse else 0


def upstream_wraps(function, n, tables):
    """Whether the upstream kernel gives a wrong output in an inverse split-stage case."""
    kind = FUNCTIONS[function][1]
    args = (inputs(function, n, 1), *tables[kind], BITS[kind])
    return split_inverse(*args, upstream=True) != split_inverse(*args)


def control_verdict(log, cases, replaced, tables):
    """Why a Helium image's log is not that of the upstream kernels in replaced (type names), or None when it
    is."""
    lines = [line.strip() for line in log.splitlines()]
    if any(line.startswith('PASS:') for line in lines):
        return 'the image reported PASS'
    expected_lines = set()
    for f, (name, _, _) in enumerate(FUNCTIONS):
        mine = [c for c in cases if c[0] == f]
        count = len([c for c in mine if upstream_reach(c[0], c[2], replaced)])
        if count:
            expected_lines.add(f'FAIL: {name} {count} of {len(mine)} cases touch up to {UPSTREAM_REACH} elements '
                               'past pSrc (0 written)')
        wrong = [c for c in mine if f in SPLIT and c[2] and FUNCTIONS[f][1] in replaced
                 and upstream_wraps(f, c[1], tables)]
        if wrong:
            expected_lines.add(f'FAIL: {name} {len(wrong)} of {len(mine)} cases give a wrong output')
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
                        default=REPO / 'Testing/cmake/target/corstone300_tests.ld',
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
                        help='Upstream arm_rfft_q31.c or arm_rfft_q15.c replacing the checkout file of the same '
                             'name (negative control)')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(s).name for s in KERNELS}
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    replaced = tuple(t for t, s in zip(TYPES, KERNELS) if Path(s).name in replacements)
    sources = [replacements.get(Path(s).name, REPO / s) for s in KERNELS] + [REPO / s for s in LIBRARY]
    sources += [here / 'mve_rfft_input_bound.c', here / 'corstone300_console.c']
    is_clang = 'clang' in Path(args.compiler).name
    tables = {kind: master_tables(kind) for kind in TYPES}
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
        cases = plan(image_functions(image))
        (build / 'rfft_input_bound_cases.h').write_text(header(cases, tables))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  '-DDISABLEFLOAT16', f'-DBOUND_IMAGE="{image}"', f'-DBOUND_EXPECT_HELIUM={int(image == "helium")}']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for include in [build, REPO / 'Include', REPO / 'PrivateInclude', args.cmsis_core / 'Include',
                        device / 'Include']:
            cflags += ['-I' + str(include.resolve())]
        objects = []
        for source in sources:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_rfft_input_bound.elf'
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
            verdict = control_verdict(log, cases, replaced, tables)
            if verdict:
                print(f'negative control did not fail as expected ({image}): {verdict}')
                raise SystemExit(1)
            print(f'negative control failed as expected ({image}) for ' + ', '.join(sorted(replacements)))
        elif not passed(log, result.returncode, cases, image):
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
