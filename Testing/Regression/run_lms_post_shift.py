#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check the Q15 and Q31 LMS and normalized LMS outputs at every postShift on Corstone-300 and on the host.

Each output sample is the low 32 bits of the 64-bit accumulator shifted right by 15 - postShift (q15, then
saturated to 16 bits) or 31 - postShift (q31). Cases use mu = 0, so the coefficients stay fixed and every
output and error of a block follows from the accumulator alone.

The Corstone-300 images build the kernels with Helium and loop unrolling, DSP with and without loop unrolling,
and plain C. A host build (--host-cc) runs the same cases with -fsanitize=shift-exponent.

Negative control: pass the upstream arm_lms_q15.c, arm_lms_norm_q15.c, arm_lms_q31.c and arm_lms_norm_q31.c
through --source. The Corstone-300 images must still pass every case, since a register shift by 32 gives 0 on
the target and the upstream output is then the low word of the accumulator, as after the fix. The host build
must report the shift by 32 in each of the four upstream kernels and mismatch at postShift 15 and 31 only.
"""
import argparse
import itertools
import os
from pathlib import Path
import random
import re
import subprocess

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TYPES = ('q15', 'q31')
BITS = {'q15': 16, 'q31': 32}
TOP = {'q15': 15, 'q31': 31}
TAPS = (1, 2, 3, 4, 5, 8)
BLOCK = 6
DATA = ('random', 'edge', 'scaled', 'max', 'min')
KERNELS = ('arm_lms_q15.c', 'arm_lms_norm_q15.c', 'arm_lms_q31.c', 'arm_lms_norm_q31.c')
INITS = ('arm_lms_init_q15.c', 'arm_lms_norm_init_q15.c', 'arm_lms_init_q31.c', 'arm_lms_norm_init_q31.c')
# image, cpu, ARM_MATH_DSP, ARM_MATH_MVEI, ARM_MATH_LOOPUNROLL
BUILDS = (('helium_unroll', 'cortex-m55', 1, 1, 1),
          ('dsp_unroll', 'cortex-m55+nomve', 1, 0, 1),
          ('dsp', 'cortex-m55+nomve', 1, 0, 0),
          ('plain_c', 'cortex-m55+nomve+nodsp', 0, 0, 0))
HOST_BUILDS = (('host_unroll', 1), ('host', 0))
DELTA = {'q15': 5, 'q31': 0x100}


def lo_hi(kind):
    return -(1 << (BITS[kind] - 1)), (1 << (BITS[kind] - 1)) - 1


def wrap(x, bits):
    half = 1 << (bits - 1)
    return ((x + half) & ((1 << bits) - 1)) - half


def sat(x, bits):
    return max(-(1 << (bits - 1)), min((1 << (bits - 1)) - 1, x))


def outputs(kind, row):
    """Outputs and errors of one block, as the kernels compute them after the fix."""
    norm, taps, post_shift, coefs, state, inputs, refs = row
    buf = state + inputs
    shift = TOP[kind] - post_shift
    out, err = [], []
    for n in range(len(inputs)):
        acc = sum(x * c for x, c in zip(buf[n:n + taps], coefs))
        assert -(1 << 63) <= acc < (1 << 63)
        y = wrap(acc >> shift, 32)
        if kind == 'q15':
            y = sat(y, 16)
            e = wrap(refs[n] - y, 16)
        else:
            e = refs[n] - y
        out.append(y)
        err.append(e)
    return out, err


def recip_inputs(kind, inputs, state):
    """The values the normalized kernels pass to arm_recip_q15/q31 (energy + DELTA), in order."""
    buf, energy, x0, values = state + inputs, 0, 0, []
    for n, sample in enumerate(inputs):
        if kind == 'q15':
            energy = sat(energy - ((x0 * x0) >> 15) + ((sample * sample) >> 15), 16)
            values.append(wrap(energy + DELTA[kind], 16))
        else:
            t = (energy << 32) - ((x0 * x0) << 1)
            u = ((sample * sample) << 1) + (wrap(t >> 32, 32) << 32)
            for v in (t, (x0 * x0) << 1, (sample * sample) << 1, u):
                assert -(1 << 63) <= v < (1 << 63)
            energy = sat(u >> 32, 32)
            values.append(wrap(energy + DELTA[kind], 32))
        x0 = buf[n]
    return values


def norm_defined(kind, inputs, state):
    """True when arm_recip_q15/q31 sees neither 0 nor the most negative value, where its shifts are undefined."""
    try:
        values = recip_inputs(kind, inputs, state)
    except AssertionError:
        return False
    return not any(v in (0, lo_hi(kind)[0]) for v in values)


def edges(kind):
    lo, hi = lo_hi(kind)
    return (lo, lo + 1, -(1 << (BITS[kind] - 2)), -1, 0, 1, 1 << (BITS[kind] - 2), hi)


def cases(kind):
    """Rows (norm, taps, post_shift, coefs, state, inputs, refs): every postShift by TAPS by DATA, LMS and NLMS."""
    rng = random.Random(f'lms_post_shift {kind}')
    lo, hi = lo_hi(kind)
    rows = []
    for norm, post_shift, taps, data in itertools.product((0, 1), range(TOP[kind] + 1), TAPS, DATA):
        # Q31 coefficients are limited so that the sum of taps products cannot leave the 64-bit accumulator;
        # the normalized Q31 kernel squares its inputs into 64 bits, so they avoid the most negative value.
        clim = hi if kind == 'q15' or taps == 1 else (1 << 31) >> (taps - 1).bit_length()
        xlo = lo + 1 if kind == 'q31' and norm else lo
        for _ in range(1000):
            if data == 'random':
                coefs = [rng.randint(-clim, min(clim, hi)) for _ in range(taps)]
                xs = [rng.randint(xlo, hi) for _ in range(taps - 1 + BLOCK)]
            elif data == 'edge':
                coefs = [max(-clim, min(clim, rng.choice(edges(kind)))) for _ in range(taps)]
                xs = [max(xlo, rng.choice(edges(kind))) for _ in range(taps - 1 + BLOCK)]
            elif data in ('max', 'min'):
                # Every product at the largest magnitude the limits allow: positive (max) or negative (min).
                coefs = [lo if kind == 'q15' or taps == 1 else -clim] * taps
                xs = [xlo if data == 'max' else hi] * (taps - 1 + BLOCK)
            else:
                small = 1 << (BITS[kind] // 2 + post_shift // 2)
                coefs = [rng.randint(-min(clim, small), min(clim, small) - 1) for _ in range(taps)]
                xs = [rng.randint(max(xlo, -small), small - 1) for _ in range(taps - 1 + BLOCK)]
            state, inputs = xs[:taps - 1], xs[taps - 1:]
            if not norm or norm_defined(kind, inputs, state):
                break
        else:
            raise RuntimeError(f'no defined normalized {kind} case for taps={taps} post_shift={post_shift}')
        row = (norm, taps, post_shift, coefs, state, inputs, [0] * BLOCK)
        refs = []
        for y in outputs(kind, row)[0]:
            # A Q31 reference keeps ref - out within range: the kernels subtract in 32 bits.
            rlo, rhi = (lo, hi) if kind == 'q15' else (max(lo, lo + y), min(hi, hi + y))
            refs.append(max(rlo, min(rhi, rng.choice(edges(kind)))) if data == 'edge' else rng.randint(rlo, rhi))
        rows.append(row[:6] + (refs,))
    return rows


def lit(value):
    return f'({value + 1} - 1)' if value == -(1 << 31) else str(value)


def header():
    text = []
    for kind in TYPES:
        table, data = [], []
        rows = cases(kind)
        for norm, taps, post_shift, coefs, state, inputs, refs in rows:
            out, err = outputs(kind, (norm, taps, post_shift, coefs, state, inputs, refs))
            table.append(f'    {{{norm}, {taps}, {BLOCK}, {post_shift}, {len(data)}U}},')
            assert all(lo_hi(kind)[0] <= v <= lo_hi(kind)[1] for v in err)
            data += coefs + state + inputs + refs + out + err
        name = kind.upper()
        text.append(f'#define {name}_CASE_COUNT {len(rows)}U\n'
                    f'static const lms_case_t {name}_CASES[{name}_CASE_COUNT] = {{\n' + '\n'.join(table) + '\n};\n'
                    f'static const {kind}_t {name}_DATA[{len(data)}] = {{\n'
                    + '\n'.join('    ' + ', '.join(lit(e) for e in data[i:i + 12]) + ','
                                for i in range(0, len(data), 12)) + '\n};\n')
    return '\n'.join(text)


def passed_line(image):
    return f'PASS: {len(cases("q15"))} q15 and {len(cases("q31"))} q31 LMS post-shift cases ({image})'


def verdict(image, log, returncode):
    """True when an image passed every case."""
    lines = [line.strip() for line in log.splitlines()]
    return returncode == 0 and passed_line(image) in lines and not any(line.startswith('FAIL:') for line in lines)


UBSAN = re.compile(r'(arm_lms(?:_norm)?_q(?:15|31))\.c:\d+:\d+: runtime error: shift exponent 32 ')
MASKS = re.compile(r'FAIL: post_shift masks q15 lms=0x([0-9a-f]+) norm=0x([0-9a-f]+) '
                   r'q31 lms=0x([0-9a-f]+) norm=0x([0-9a-f]+)$')


def host_control_verdict(log, returncode):
    """True when the host build of the upstream kernels exits normally (0, or 1 for mismatches), reports the shift
    by 32 in all four kernels and every mismatch is at postShift 15 (q15) or 31 (q31)."""
    if returncode not in (0, 1):
        return False
    if {m.group(1) for m in UBSAN.finditer(log)} != {k[:-2] for k in KERNELS}:
        return False
    if 'runtime error' in UBSAN.sub('', log):
        return False
    masks = [MASKS.search(line.strip()) for line in log.splitlines()]
    masks = [m for m in masks if m]
    if not masks:
        return 'PASS:' in log
    allowed = (1 << 15, 1 << 15, 1 << 31, 1 << 31)
    return all(int(v, 16) & ~a == 0 for v, a in zip(masks[0].groups(), allowed))


def fvp_command(args, env):
    if args.fvp_root:
        root = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(root / p) for p in
            ('python/lib', 'fmtplib', 'models/Linux64_GCC-9.3')] + [env.get('LD_LIBRARY_PATH', '')])
        fvp = root / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        fvp = args.fvp.resolve()
    cmd = [str(fvp)]
    for setting in ('mps3_board.visualisation.disable-visualisation=1', 'mps3_board.uart0.out_file=-',
                    'mps3_board.uart0.unbuffered_output=1', 'mps3_board.uart0.shutdown_on_eot=1',
                    'mps3_board.uart0.shutdown_tag=EXITTHESIM'):
        cmd += ['-C', setting]
    for port in (0, 1, 2, 5):
        cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
    return cmd


def library_sources(sources):
    fi = REPO / 'Source/FilteringFunctions'
    return ([sources.get(k, fi / k) for k in KERNELS] + [fi / k for k in INITS]
            + [REPO / 'Source/CommonTables/arm_common_tables.c'])


def run_host(args, build, sources, cases_header, unroll, image):
    build.mkdir(parents=True, exist_ok=True)
    (build / 'lms_post_shift_cases.h').write_text(cases_header)
    flags = ['-O2', '-std=c11', '-D__GNUC_PYTHON__', '-DLMS_HOST', f'-DLMS_IMAGE="{image}"',
             '-fsanitize=shift-exponent']
    if unroll:
        flags.append('-DARM_MATH_LOOPUNROLL')
    for inc in (build, REPO / 'Include', REPO / 'PrivateInclude'):
        flags.append('-I' + str(inc))
    exe = build / 'lms_post_shift'
    subprocess.run([args.host_cc, *flags, *map(str, library_sources(sources)), str(HERE / 'lms_post_shift.c'),
                    '-o', str(exe)], check=True)
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
    return result.returncode, result.stdout + result.stderr


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True)
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path, default=REPO / 'Testing/cmake/target/corstone300_tests.ld')
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument('--fvp-root', type=Path)
    model.add_argument('--fvp', type=Path)
    parser.add_argument('--compiler', default='arm-none-eabi-gcc')
    parser.add_argument('--linker', default='arm-none-eabi-gcc')
    parser.add_argument('--host-cc', default='cc', help='host C compiler with UBSan (gcc or clang)')
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='upstream LMS kernel replacing the checkout file of the same name (negative control)')
    args = parser.parse_args(argv)
    sources = {}
    for source in args.source:
        if source.name not in KERNELS or source.name in sources or not source.is_file():
            parser.error(f'--source must name existing files among {", ".join(KERNELS)}, each once')
        sources[source.name] = source.resolve()
    if sources and len(sources) != len(KERNELS):
        parser.error('the negative control replaces all four kernels')
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    cases_header = header()
    env = os.environ.copy()
    fvp = fvp_command(args, env)
    failed = False
    for image, cpu, dsp, mve, unroll in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'lms_post_shift_cases.h').write_text(cases_header)
        flags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                 '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                 f'-DLMS_EXPECT_DSP={dsp}', f'-DLMS_EXPECT_MVE={mve}', f'-DLMS_IMAGE="{image}"']
        if unroll:
            flags.append('-DARM_MATH_LOOPUNROLL')
        if 'clang' in Path(args.compiler).name:
            flags.insert(0, '--target=arm-none-eabihf')
        for inc in (build, REPO / 'Include', REPO / 'PrivateInclude', args.cmsis_core / 'Include',
                    device / 'Include'):
            flags.append('-I' + str(inc.resolve()))
        objects = []
        for source in library_sources(sources) + [HERE / 'lms_post_shift.c', HERE / 'corstone300_console.c']:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'lms_post_shift.elf'
        subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *objects,
                        str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                        '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                        '-I' + str(device / 'Include'), '-L' + str(args.platform_linker.resolve().parent),
                        '-T' + str(args.platform_linker.resolve()), '--specs=nosys.specs',
                        '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
        result = subprocess.run(fvp + ['-a', str(elf)], env=env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        if not verdict(image, log, result.returncode):
            print(f'{image}: {"upstream kernels differ on the target" if sources else "failed"}')
            failed = True
    for image, unroll in HOST_BUILDS:
        returncode, log = run_host(args, args.build_dir.resolve() / image, sources, cases_header, unroll, image)
        (args.build_dir.resolve() / image / 'run.log').write_text(log)
        print(log)
        if sources:
            if host_control_verdict(log, returncode):
                print(f'{image}: negative control failed as expected (shift by 32 in all four upstream kernels)')
            else:
                print(f'{image}: negative control did not report the shift by 32 in all four upstream kernels')
                failed = True
        elif 'runtime error' in log or not verdict(image, log, returncode):
            failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
