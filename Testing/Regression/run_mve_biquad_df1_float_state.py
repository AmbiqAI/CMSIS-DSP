#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the float biquad DF1 state regression (arm_biquad_cascade_df1_f32, arm_biquad_cascade_df1_f16) on
Corstone-300 (M55).

One 48-sample stream per type goes through 1-3 stages of two coefficient sets, cut into calls in 15 ways (one
block, blocks of 1-9 and 17, a leading and a trailing 1-sample call, mixed sizes, zero-length calls). After every
call the image checks the state bit for bit (see mve_biquad_df1_float_state.c); at the end of the stream it
compares the output with a double-precision reference computed here and with its own one-block output, within
the bounds of Arm's BIQUADF32 and BIQUADF16 suites (BOUNDS). The regression compiles with the given compiler (Arm
GNU or ATfE clang) and links with an Arm GNU toolchain. Two images are built and run, Helium (-mcpu=cortex-m55)
and scalar (-mcpu=cortex-m55+nomve, the plain C paths); each must pass. Built with Arm GNU, the scalar image
leaves the f16 kernel out (see image_types).

For the negative control, pass unmodified upstream copies of the kernels through --source; each replaces the
checkout's file of the same name. The upstream Helium kernels store 0 as x[n-2] after a 1-sample call, so the
Helium image must fail the state check in exactly the cases upstream_state_failures() names, and the stream
check in at least the cases made of 1-sample calls; the scalar image must still pass.
"""
import argparse
import os
import random
import re
import struct
import subprocess
from pathlib import Path

FI = 'FilteringFunctions/'
TYPES = ('f32', 'f16')
KERNELS = [FI + f'arm_biquad_cascade_df1_{t}.c' for t in TYPES]
INITS = [FI + f'arm_biquad_cascade_df1_init_{t}.c' for t in TYPES]
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
N = 48
MAX_STAGES = 3
# Stable sections {b0, b1, b2, a1, a2} in the library's sign convention, each with b2 != 0.
SETS = (
    ((0.5, 0.25, 0.375, 0.5, -0.25), (1.0, 0.5, -0.25, -0.25, -0.125), (0.625, 0.5, 0.375, 0.375, -0.5)),
    ((0.20657, 0.41314, 0.20657, 0.36953, -0.19582), (0.9, -0.3, 0.45, 0.7, -0.4), (0.35, 0.6, -0.15, -0.2, -0.3)),
)
# A pattern is repeated until the stream is used up; the last call takes what is left.
SPLITS = (
    ('whole', (N,)),
    ('ones', (1,)),
    ('twos', (2,)),
    ('threes', (3,)),
    ('fours', (4,)),
    ('fives', (5,)),
    ('sixes', (6,)),
    ('sevens', (7,)),
    ('eights', (8,)),
    ('nines', (9,)),
    ('seventeens', (17,)),
    ('one_then_rest', (1, N - 1)),
    ('rest_then_one', (N - 1, 1)),
    ('mixed', (1, 4, 1, 8, 1, 3, 1, 2, 1, 9, 1, 5, 1, 7, 1, 2)),
    ('zeros', (0, 1, 0, 3, 0, 1, 1, 0, 8, 1, 0, 16, 1, 0, 16, 0)),
)
# Arm's bounds against a double-precision reference. BIQUADF32.cpp: SNR_THRESHOLD 94 and REL_ERROR 2.0e-4, where
# the relative error is |a - b| / ((|a| + |b|) / 2). BIQUADF16.cpp: SNR_THRESHOLD 27, ABS_ERROR 1.0e-1 and
# REL_ERROR 5.0e-2, |a - b| <= abs + rel * |b|; the image takes the smaller magnitude of the two.
BOUNDS = {'f32': {'snr_db': 94.0, 'abs': 0.0, 'rel': 2.0e-4}, 'f16': {'snr_db': 27.0, 'abs': 1.0e-1, 'rel': 5.0e-2}}
# The f32 bound is purely relative, so the reference must stay away from zero.
MIN_REFERENCE = 0.125
PACK = {'f32': ('<f', '<I'), 'f16': ('<e', '<H')}


def rounded(value, kind):
    return struct.unpack(PACK[kind][0], struct.pack(PACK[kind][0], value))[0]


def bits(value, kind):
    return struct.unpack(PACK[kind][1], struct.pack(PACK[kind][0], value))[0]


def sizes(pattern):
    """The blockSize of each call for a pattern over the N-sample stream."""
    if any(not 0 <= n <= N for n in pattern) or sum(pattern) == 0:
        raise ValueError(f'pattern {pattern} does not cover the stream')
    out, used, i = [], 0, 0
    while used < N or i < len(pattern):
        n = min(pattern[i % len(pattern)], N - used)
        out.append(n)
        used += n
        i += 1
    return out


def df1(stages, x, calls=None, short_block_defect=False):
    """Direct form I cascade in double precision, one call per entry of calls.

    short_block_defect models the upstream Helium kernels: a 1-sample call stores 0 as x[n-2].
    """
    state = [[0.0] * 4 for _ in stages]
    out, pos = [], 0
    for n in calls if calls is not None else [len(x)]:
        signal = x[pos:pos + n]
        for s, (b0, b1, b2, a1, a2) in enumerate(stages):
            x1, x2, y1, y2 = state[s]
            stage_out = []
            for v in signal:
                y = b0 * v + b1 * x1 + b2 * x2 + a1 * y1 + a2 * y2
                stage_out.append(y)
                x2, x1, y2, y1 = x1, v, y1, y
            if short_block_defect and n == 1:
                x2 = 0.0
            state[s] = [x1, x2, y1, y2]
            signal = stage_out
        out += signal
        pos += n
    return out


def within(kind, got, ref):
    bound = BOUNDS[kind]
    if kind == 'f32':
        return abs(got - ref) <= bound['rel'] * (abs(got) + abs(ref)) / 2
    return abs(got - ref) <= bound['abs'] + bound['rel'] * min(abs(got), abs(ref))


def snr_ok(kind, got, ref):
    signal = sum(r * r for r in ref)
    error = sum((g - r) ** 2 for g, r in zip(got, ref))
    return error == 0 or signal / error >= 10 ** (BOUNDS[kind]['snr_db'] / 10)


def inputs(kind):
    rng = random.Random(1905)
    return [rounded(2.0 + 2.0 * rng.random(), kind) for _ in range(N)]


def coefficients(kind):
    return [[tuple(rounded(c, kind) for c in stage) for stage in group] for group in SETS]


def image_types(image, is_clang):
    """The kernels an image runs. For a CPU with FP16 but without MVE, Arm GNU 14.3.1 loads and stores __fp16
    with vld1.16/vst1.16, Advanced SIMD instructions the Cortex-M55 does not have, so its scalar image faults in
    any float16 code; ATfE uses vldr.16/vstr.16."""
    return TYPES if image == 'helium' or is_clang else TYPES[:1]


def plan(kinds=TYPES):
    """(cases, references) for the given kernels: cases are (type, set, stages, split) indices, the one-block
    split first for each (type, set, stages); references[(type, set, stages)] is the double-precision output."""
    for name, pattern in SPLITS:
        if sum(sizes(pattern)) != N:
            raise ValueError(f'split {name} does not cover the stream')
    if SPLITS[0][1] != (N,):
        raise ValueError('the one-block split must come first')
    cases, references = [], {}
    for t, kind in enumerate(TYPES):
        if kind not in kinds:
            continue
        x = inputs(kind)
        for g, group in enumerate(coefficients(kind)):
            for b0, b1, b2, a1, a2 in group:
                if b2 == 0 or not (abs(a2) < 1 and abs(a1) < 1 - a2):
                    raise ValueError(f'set {g} needs stable sections with b2 != 0')
            for stages in range(1, MAX_STAGES + 1):
                ref = df1(group[:stages], x)
                if min(abs(r) for r in ref) < MIN_REFERENCE:
                    raise ValueError(f'{kind} set {g} stages {stages}: a reference output is too close to zero')
                references[(t, g, stages)] = ref
                cases += [(t, g, stages, s) for s in range(len(SPLITS))]
    return cases, references


def upstream_state_failures(cases):
    """The cases the upstream Helium kernels fail bit for bit: a 1-sample call after the first sample stores 0
    where x[n-2] is the previous call's last input, which is never 0 here."""
    failing = set()
    for case in cases:
        pos = 0
        for n in sizes(SPLITS[case[3]][1]):
            if n == 1 and pos > 0:
                failing.add(case)
            pos += n
    return failing


def header(cases, references):
    def table(ctype, name, values, fmt, per_line):
        body = ',\n'.join('    ' + ', '.join(fmt(v) for v in values[i:i + per_line])
                          for i in range(0, len(values), per_line))
        return f'static const {ctype} {name}[{len(values)}] = {{\n{body}\n}};\n'

    text = f'#define BQ_N {N}U\n#define BQ_MAX_STAGES {MAX_STAGES}U\n#define BQ_SETS {len(SETS)}U\n'
    for kind in TYPES:
        b = BOUNDS[kind]
        text += (f'#define BQ_{kind.upper()}_SNR_RATIO {10 ** (b["snr_db"] / 10)!r}\n'
                 f'#define BQ_{kind.upper()}_ABS {b["abs"]!r}\n#define BQ_{kind.upper()}_REL {b["rel"]!r}\n')
    for kind, ctype, width in (('f32', 'uint32_t', 8), ('f16', 'uint16_t', 4)):
        def word(v, kind=kind, width=width):
            return f'0x{bits(v, kind):0{width}X}U'
        text += table(ctype, f'BQ_X_{kind.upper()}', inputs(kind), word, 8)
        text += table(ctype, f'BQ_C_{kind.upper()}', [c for group in coefficients(kind) for stage in group
                                                     for c in stage], word, 5)
    ref_offset, ref_values = {}, []
    for key, ref in references.items():
        ref_offset[key] = len(ref_values)
        ref_values += ref
    text += table('double', 'BQ_REF', ref_values, float.hex, 4)
    flat, rows = [], []
    for name, pattern in SPLITS:
        calls = sizes(pattern)
        rows.append(f'    {{"{name}", {len(flat)}, {len(calls)}}},')
        flat += calls
    text += table('uint8_t', 'BQ_SPLIT_SIZES', flat, str, 16)
    text += f'static const bq_split_t BQ_SPLITS[{len(rows)}] = {{\n' + '\n'.join(rows) + '\n};\n'
    rows = [f'    {{{t}, {g}, {stages}, {s}, {ref_offset[(t, g, stages)]}}},' for t, g, stages, s in cases]
    return text + f'static const bq_case_t BQ_CASES[{len(rows)}] = {{\n' + '\n'.join(rows) + '\n};\n'


FAIL_LINE = re.compile(r'FAIL: (arm_biquad_cascade_df1_f(?:32|16)) set=(\d+) stages=(\d+) split=(\w+) (\w+):')


def failures(log):
    """({check: set of (type, set, stages, split)}, other FAIL lines) from an image's log."""
    names = [name for name, _ in SPLITS]
    found, other = {}, []
    for line in (raw.strip() for raw in log.splitlines()):
        m = FAIL_LINE.match(line)
        if m and m.group(4) in names:
            case = (TYPES.index(m.group(1)[-3:]), int(m.group(2)), int(m.group(3)), names.index(m.group(4)))
            found.setdefault(m.group(5), set()).add(case)
        elif line.startswith('FAIL:'):
            other.append(line)
    return found, other


def control_verdict(log, cases, replaced):
    """Why the Helium log of a negative control is not the upstream defect's, or None when it is.

    replaced holds the indices in TYPES of the kernels taken from upstream."""
    found, other = failures(log)
    if 'PASS:' in log:
        return 'the image reported PASS'
    if set(found) - {'state', 'stream'}:
        return f'unexpected checks failed: {sorted(set(found) - {"state", "stream"})}'
    state, stream = found.get('state', set()), found.get('stream', set())
    expected = {c for c in upstream_state_failures(cases) if c[0] in replaced}
    if state != expected:
        return (f'state check failed in {len(state)} cases, expected {len(expected)}; '
                f'missing {sorted(expected - state)[:3]}, extra {sorted(state - expected)[:3]}')
    ones = {c for c in expected if SPLITS[c[3]][0] == 'ones'}
    if not ones <= stream or not stream <= expected:
        return 'stream check did not fail in every 1-sample-call case, or failed outside the state failures'
    summaries = []
    for t in sorted(replaced):
        count = len({c for c in expected if c[0] == t})
        total = len([c for c in cases if c[0] == t])
        summaries.append(f'FAIL: arm_biquad_cascade_df1_{TYPES[t]} {count} of {total} cases')
    if sorted(other) != sorted(summaries):
        return f'FAIL lines other than the per-case ones are {other}, expected {summaries}'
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
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(s).name for s in KERNELS}
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    replaced = {i for i, s in enumerate(KERNELS) if Path(s).name in replacements}
    sources = [replacements.get(Path(s).name, repo / 'Source' / s) for s in KERNELS]
    sources += [repo / 'Source' / s for s in INITS]
    sources += [here / 'mve_biquad_df1_float_state.c', here / 'corstone300_console.c']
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
        cases, references = plan(kinds)
        (build / 'biquad_df1_float_cases.h').write_text(header(cases, references))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DBQ_IMAGE="{image}"', f'-DBQ_EXPECT_MVE={int(image == "helium")}',
                  f'-DBQ_EXPECT_F16={int("f16" in kinds)}']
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
        elf = build / 'mve_biquad_df1_float_state.elf'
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        expected = f'PASS: {len(cases)} biquad DF1 float state cases ({image})'
        # The UART shutdown path returns zero even when the test reports failure.
        if replaced and image == 'helium':
            verdict = control_verdict(log, cases, replaced)
            if verdict:
                print(f'negative control did not fail as expected: {verdict}')
                raise SystemExit(1)
            print('negative control failed as expected for '
                  + ', '.join(Path(KERNELS[t]).stem for t in sorted(replaced)))
        elif result.returncode or 'FAIL:' in log or expected not in log:
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
