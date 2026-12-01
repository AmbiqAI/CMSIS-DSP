#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the FastMath regression (vlog q15/q31/f32, vexp f32, atan2 f32) on Corstone-300 (M55).

Two images, Helium and +nomve, must both pass. vlog_q15/q31 compare bit for bit: the cases here against a Python
port of the scalar code, and every q15 input plus --random-blocks blocks of random q31 inputs against the scalar
path of the same source built with ARM_MATH_AUTOVECTORIZE. vlog_f32 and vexp_f32 compare with the target's
logf/expf: the IEEE class of an infinite or NaN result, the hct FastMath tolerance otherwise. atan2_f32 checks
the signed-zero quadrant, the (0, 0) status and the x = 0 axis exactly. The regression compiles with the given
compiler (Arm GNU or an LLVM clang) and the library's -ffast-math, and links with an Arm GNU toolchain.

Negative control: pass unmodified upstream copies of the kernels through --source and the upstream
arm_vec_math.h through --vec-math-header (put ahead of Include/). With Arm GNU both images must then
report FAIL; with LLVM the Helium image must report FAIL and the +nomve image must pass as usual.
"""
import argparse
import math
import os
import random
import shutil
import struct
import subprocess
from pathlib import Path

FM = 'FastMathFunctions/'
KERNELS = ['arm_vlog_q15.c', 'arm_vlog_q31.c', 'arm_vlog_f32.c', 'arm_vexp_f32.c', 'arm_atan2_f32.c']
IMAGES = [('helium', 'cortex-m55'), ('nomve', 'cortex-m55+nomve')]
ARM_MATH_SUCCESS, ARM_MATH_NANINF = 0, -4
CANARY32 = 0x5A5A5A5A


def wrap(value, bits):
    half = 1 << (bits - 1)
    return (value + half) % (1 << bits) - half


def clz32(u):
    return 32 - u.bit_length()


def log_q15(src):
    # arm_scalar_log_q15 with its C conversions.
    u = src & 0xFFFF
    c = clz32(u) - 16
    x = u >> (1 - c) if c - 1 < 0 else (u << (c - 1)) & 0xFFFF
    y, inc = 0, (1 << 15) >> 5
    for _ in range(15):
        x = ((x * x) >> 14) & 0xFFFF
        if x >= 1 << 15:
            y += inc
            x >>= 1
        inc >>= 1
    tmp = wrap(y - (c << 11), 16)
    return wrap((tmp * 0x58B9) >> 15, 16)


def log_q31_trace(src):
    # arm_scalar_log_q31; also returns whether a squaring landed exactly on the threshold.
    u = src & 0xFFFFFFFF
    c = clz32(u)
    x = u >> (1 - c) if c - 1 < 0 else (u << (c - 1)) & 0xFFFFFFFF
    y, inc, tie = 0, (1 << 31) >> 6, False
    for _ in range(31):
        x = ((x * x) >> 30) & 0xFFFFFFFF
        tie |= x == 1 << 31
        if x >= 1 << 31:
            y += inc
            x >>= 1
        inc >>= 1
    tmp = wrap(y - wrap(c << 26, 32), 32)
    return wrap((tmp * 0x58B90BFB) >> 31, 32), tie


def log_q31(src):
    return log_q31_trace(src)[0]


def f32_bits(v):
    return struct.unpack('<I', struct.pack('<f', v))[0]


def q31_ties():
    # Inputs whose scalar trace squares exactly onto 2^31 (the >= threshold), at the first step and earlier
    # ones: x * x >> 30 == 2^31 at x = 1518500250, and each predecessor squares (halved or not) onto it.
    found, frontier = set(), {1518500250}
    for _ in range(4):
        nxt = set()
        for x in frontier:
            for target in (x, 2 * x, 2 * x + 1):
                lo = 1 + math.isqrt((target << 30) - 1)
                for p in range(lo, lo + 2):
                    if (p * p) >> 30 == target and (1 << 30) <= p < 1 << 31:
                        nxt.add(p)
        for x in frontier:
            # normalised x has its MSB at bit 30; positive inputs x >> k with no low bits lost, negatives 2x, 2x+1
            for k in range(31):
                if (x >> k) << k == x:
                    found.add(x >> k)
            found |= {wrap(2 * x, 32), wrap(2 * x + 1, 32)}
        frontier = nxt
    out = sorted(found)
    assert all(log_q31_trace(v)[1] for v in out)
    return out


def vector_lanes(values, lanes):
    # Pad with leading values to a whole number of vectors, so every value reaches the Helium path
    # rather than the scalar tail (the n-length cases cover the tails).
    return values + values[:-len(values) % lanes]


def fixed_cases(bits, rng, extra):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    edges = {0, 1, -1, 2, -2, lo, hi, lo + 1, hi - 1}
    for k in range(bits - 1):
        edges |= {1 << k, (1 << k) - 1, (1 << k) + 1, -(1 << k), -(1 << k) - 1}
    edges = sorted(v for v in edges | set(extra) if lo <= v <= hi)
    out = [('edges', vector_lanes(edges, 128 // bits))]
    for n in list(range(0, 10)) + [15, 16, 17, 35, 255]:
        out.append((f'n{n}_full', [rng.randint(lo, hi) for _ in range(n)]))
        out.append((f'n{n}_spread', [rng.randint(lo, hi) >> rng.randint(0, bits - 1) for _ in range(n)]))
    return out


def float_cases(rng):
    def f(v):
        return f32_bits(v)
    special = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001,
               0x00000001, 0x80000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0xFF7FFFFF]
    log_edges = special + [f(v) for v in (1.0, -1.0, 2.718281828, 0.5, 2.0, 1e-30, 1e30, -1e-30)]
    log_edges += [1 << k for k in range(23)] + [0x00200000 | 0x1234, 0x00400000, f(1.17549435e-38 / 4)]
    exp_edges = special + [f(v) for v in (1.0, -1.0, 0.5, 88.0, 88.72283, 88.8, 89.0, 90.0, 100.0, 1000.0,
                                          -87.3, -87.34, -88.0, -100.0, -103.9, -104.0, -129.0, -200.0)]
    exp_edges += [0x42B17216, 0x42B17217, 0x42B17218, 0xC2AEAC4F, 0xC2AEAC50]
    out = []
    for exp_fn, edges, tag in ((0, log_edges, 'vlog'), (1, exp_edges, 'vexp')):
        out.append((f'{tag}_edges', exp_fn, vector_lanes(edges, 4)))
        for n in list(range(1, 10)) + [16, 17, 255]:
            out.append((f'{tag}_edges_n{n}', exp_fn, [rng.choice(edges) for _ in range(n)]))
    return out


def atan2_cases():
    pi, pi_half = 0x40490FDB, 0x3FC90FDB
    out = []
    for x in (-2.5, -1.0, -3.0e38, -1.17549435e-38, -1e-30, -0.125):
        out.append((0x00000000, f32_bits(x), ARM_MATH_SUCCESS, pi))
        out.append((0x80000000, f32_bits(x), ARM_MATH_SUCCESS, pi | 0x80000000))
    for y in (0x00000000, 0x80000000):
        for x in (0x00000000, 0x80000000):
            out.append((y, x, ARM_MATH_NANINF, CANARY32))
    for x in (0x00000000, 0x80000000):
        out.append((f32_bits(1.25), x, ARM_MATH_SUCCESS, pi_half))
        out.append((f32_bits(-1.25), x, ARM_MATH_SUCCESS, pi_half | 0x80000000))
    return out


def header(random_blocks):
    rng = random.Random(105)
    q15 = fixed_cases(16, rng, [])
    q31 = fixed_cases(32, rng, q31_ties())
    floats = float_cases(rng)
    atan2 = atan2_cases()
    max_n = max([len(v) for _, v in q15 + q31] + [len(v) for _, _, v in floats] + [255])
    text = [f'#define FM_MAX_N {max_n}U', f'#define FM_RANDOM_BLOCKS {random_blocks}U',
            f'#define FM_CASE_COUNT {len(q15) + len(q31) + len(floats) + len(atan2)}U',
            'typedef struct {\n    const char *name;\n    uint32_t offset;\n    uint32_t n;\n} fm_case_t;',
            'typedef struct {\n    const char *name;\n    uint32_t offset;\n    uint32_t n;\n    int exp_fn;\n'
            '} fm_f32_case_t;',
            'typedef struct {\n    uint32_t y;\n    uint32_t x;\n    arm_status status;\n    uint32_t result;\n'
            '} fm_atan2_case_t;']

    def table(cases, ctype, mask, model, prefix):
        data, expected, rows, offset = [], [], [], 0
        for name, values in cases:
            rows.append(f'    {{"{name}", {offset}U, {len(values)}U}}')
            data += values
            expected += [model(v) for v in values]
            offset += len(values)
        width = 4 if ctype == 'q15_t' else 8
        fmt = lambda vs: ',\n'.join(f'    ({ctype})0x{v & mask:0{width}X}' for v in vs) or '    0'
        return [f'static const {ctype} {prefix}_IN[{max(1, len(data))}] = {{\n{fmt(data)}\n}};',
                f'static const {ctype} {prefix}_EXPECTED[{max(1, len(data))}] = {{\n{fmt(expected)}\n}};',
                f'static const fm_case_t {prefix}_CASES[] = {{\n' + ',\n'.join(rows) + '\n};']

    text += table(q15, 'q15_t', 0xFFFF, log_q15, 'FM_Q15')
    text += table(q31, 'q31_t', 0xFFFFFFFF, log_q31, 'FM_Q31')
    data, rows, offset = [], [], 0
    for name, exp_fn, values in floats:
        rows.append(f'    {{"{name}", {offset}U, {len(values)}U, {exp_fn}}}')
        data += values
        offset += len(values)
    text.append(f'static const uint32_t FM_F32_IN[{len(data)}] = {{\n'
                + ',\n'.join(f'    0x{v:08X}U' for v in data) + '\n};')
    text.append('static const fm_f32_case_t FM_F32_CASES[] = {\n' + ',\n'.join(rows) + '\n};')
    text.append('static const fm_atan2_case_t FM_ATAN2_CASES[] = {\n' + ',\n'.join(
        f'    {{0x{y:08X}U, 0x{x:08X}U, (arm_status)({s}), 0x{r:08X}U}}' for y, x, s, r in atan2) + '\n};')
    return '\n'.join(text) + '\n', len(q15) + len(q31) + len(floats) + len(atan2)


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
                    help='arm-none-eabi-gcc, or a clang (compiles with --target=arm-none-eabihf)')
parser.add_argument('--linker', default='arm-none-eabi-gcc', help='Arm GNU driver used to link')
parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
parser.add_argument('--build-dir', type=Path, required=True)
parser.add_argument('--source', type=Path, action='append', default=[],
                    help=f'Upstream kernel replacing the checkout file, one of {", ".join(KERNELS)} '
                         '(negative control; repeatable)')
parser.add_argument('--vec-math-header', type=Path,
                    help='Upstream arm_vec_math.h, included ahead of Include/ (negative control)')
parser.add_argument('--random-blocks', type=int, default=4096,
                    help='Random blocks of up to 255 elements for vlog_q31, and a quarter as many for the floats')
args = parser.parse_args()
overrides = {}
for source in args.source:
    if source.name not in KERNELS:
        parser.error(f'--source must be a copy of one of {", ".join(KERNELS)}')
    overrides[source.name] = source.resolve()
if args.vec_math_header is not None and args.vec_math_header.name != 'arm_vec_math.h':
    parser.error('--vec-math-header must be a copy of arm_vec_math.h')
if args.random_blocks < 4:
    parser.error('--random-blocks must be at least 4')
control = bool(overrides) or args.vec_math_header is not None
repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
build = args.build_dir.resolve()
build.mkdir(parents=True, exist_ok=True)
text, case_count = header(args.random_blocks)
(build / 'fast_math_cases.h').write_text(text)
includes = []
if args.vec_math_header is not None:
    (build / 'override').mkdir(exist_ok=True)
    shutil.copyfile(args.vec_math_header, build / 'override/arm_vec_math.h')
    includes.append(build / 'override')
device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
includes += [build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include', device / 'Include']
kernel = {k: overrides.get(k, repo / 'Source' / FM / k) for k in KERNELS}
is_clang = 'clang' in Path(args.compiler).name
env = os.environ.copy()
if args.fvp_root:
    fvp = args.fvp_root.resolve()
    env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
        ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
    model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
else:
    model_exe = args.fvp.resolve()
expected = f'PASS: {case_count} fast math cases'
failed = []
for image, cpu in IMAGES:
    out = build / image
    out.mkdir(exist_ok=True)
    cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
              '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55']
    if is_clang:
        cflags = ['--target=arm-none-eabihf'] + cflags
    cflags += ['-I' + str(Path(i).resolve()) for i in includes]
    # (source, object, extra flags): the kernels, their scalar references, the test (its checks without
    # -ffast-math, which could fold the NaN tests) and the console.
    units = [(kernel[k], out / (Path(k).stem + '.o'), []) for k in KERNELS]
    units += [(kernel[f'arm_vlog_{t}.c'], out / f'ref_vlog_{t}.o',
               ['-DARM_MATH_AUTOVECTORIZE', f'-Darm_vlog_{t}=ref_vlog_{t}']) for t in ('q15', 'q31')]
    units += [(repo / 'Source/CommonTables/arm_common_tables.c', out / 'arm_common_tables.o', []),
              (here / 'mve_fast_math_exact.c', out / 'mve_fast_math_exact.o', ['-fno-fast-math']),
              (here / 'corstone300_console.c', out / 'corstone300_console.o', [])]
    for source, obj, extra in units:
        subprocess.run([args.compiler, *cflags, *extra, '-c', str(source), '-o', str(obj)], check=True)
    elf = out / 'mve_fast_math_exact.elf'
    link = [args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *[str(o) for _, o, _ in units],
            str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
            '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'), '-I' + str(device / 'Include'),
            '-L' + str(args.platform_linker.resolve().parent), '-T' + str(args.platform_linker.resolve()),
            '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)]
    subprocess.run(link, check=True)
    cmd = [str(model_exe), '-a', str(elf)]
    for setting in ['mps3_board.visualisation.disable-visualisation=1',
                    'mps3_board.uart0.out_file=-', 'mps3_board.uart0.unbuffered_output=1',
                    'mps3_board.uart0.shutdown_on_eot=1', 'mps3_board.uart0.shutdown_tag=EXITTHESIM']:
        cmd += ['-C', setting]
    for port in [0, 1, 2, 5]:
        cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    log = result.stdout + result.stderr
    (out / 'run.log').write_text(log)
    print(f'== {image} ({cpu})\n{log}')
    # The UART shutdown path returns zero even when the test reports failure.
    # Under LLVM the +nomve image of the upstream sources passes: clang keeps the signbit(y) test in
    # arm_atan2_f32 that GCC drops under -fno-signed-zeros, and nothing else there differs.
    if control and not (is_clang and image == 'nomve'):
        if 'FAIL:' not in log or 'PASS:' in log:
            failed.append(image)
    elif result.returncode or 'FAIL:' in log or expected not in log:
        failed.append(image)
if control:
    if failed:
        print(f'negative control did not fail as expected: {", ".join(failed)}')
        raise SystemExit(1)
    print('negative control failed as expected')
elif failed:
    print(f'failed: {", ".join(failed)}')
    raise SystemExit(1)
