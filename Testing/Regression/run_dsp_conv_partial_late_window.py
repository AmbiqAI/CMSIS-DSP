#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the partial convolution window regression on Corstone-300 (M55).

arm_conv_partial_f32, _q7, _q15, _q31, _fast_q15 and _fast_q31 are called for every pair of LENGTHS, every
firstIndex of the full result and the numPoints of POINTS that fit, and once with one point too many
(ARM_MATH_ARGUMENT_ERROR). The image compares each window with the convolution sum computed from its definition
and checks that no other output sample is written. The words after each input are nonzero, so a product read
past an input changes the result. Three images are built: Helium (-mcpu=cortex-m55; these kernels have no Helium
path, so it runs the DSP one), DSP (+nomve) and plain C (+nomve+nodsp; the fast kernels have one path). Each must
pass. For the negative control pass upstream kernels through --source; the DSP image must then report a failure
for each replaced kernel, and only late windows (firstIndex > max(srcALen, srcBLen)) may fail.
"""
import argparse
import os
import random
import re
import subprocess
from pathlib import Path

FI = 'FilteringFunctions/'
KINDS = ('f32', 'q7', 'q15', 'q31', 'fast_q15', 'fast_q31')
KERNELS = [FI + f'arm_conv_partial_{k}.c' for k in KINDS]
LENGTHS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 17)
POINTS = (1, 2, 3, 5)
POOL = max(LENGTHS)
PAD = 8
BUILDS = (('helium', 'cortex-m55'), ('dsp', 'cortex-m55+nomve'), ('plain_c', 'cortex-m55+nomve+nodsp'))
# One input of the q31 and fast kernels is scaled down by log2(min(srcALen, srcBLen)) bits, as their documentation
# asks; SHIFT covers the longest pair. The f32 samples are small nonzero integers, so every sum is exact. q15 keeps
# pSrcB nonnegative: the DSP path's single-sample __SMLALD adds 1 for each product of two negative samples, a
# separate defect.
SHIFT = 5


def windows(a, b):
    """(firstIndex, numPoints) of one pair: every firstIndex, each numPoints of POINTS that fits and the rest of
    the result, deduplicated."""
    full = a + b - 1
    out = []
    for first in range(full):
        for n in sorted({p for p in POINTS if first + p <= full} | {full - first}):
            out.append((first, n))
    return out


def late(a, b, first):
    return min(a, b) > 1 and first > max(a, b)


def window_count():
    return sum(len(windows(a, b)) for a in LENGTHS for b in LENGTHS)


def late_count():
    return sum(late(a, b, f) for a in LENGTHS for b in LENGTHS for f, _ in windows(a, b))


def pools():
    """Inputs A and B per kind: POOL samples then PAD nonzero words."""
    rng = random.Random(20261207)

    def draw(lo, hi, n):
        return [rng.randint(lo, hi) for _ in range(n)]

    def nonzero(lo, hi):
        return [v or 1 for v in draw(lo, hi, PAD)]

    out = {}
    for kind, (lo, hi) in (('f32', (-128, 127)), ('q7', (-128, 127)), ('q15', (-32768, 32767)),
                           ('q31', (-2**31, 2**31 - 1))):
        a = draw(lo, hi, POOL) + nonzero(lo, hi)
        b = draw(lo, hi, POOL) + nonzero(lo, hi)
        if kind == 'f32':
            # Under -ffast-math 0.0f + x * 0.0f may keep the sign of a negative zero product.
            a, b = [v or 1 for v in a], [v or 1 for v in b]
        if kind == 'q15':
            b = [abs(v) if v != -32768 else 32767 for v in b]
        if kind == 'q31':
            b = [v >> SHIFT for v in b]
        out[kind] = (a, b)
    out['fast_q15'] = (out['q15'][0], [v >> SHIFT for v in out['q15'][1]])
    out['fast_q31'] = out['q31']
    return out


def header(p):
    lines = [f'#define CPL_POOL {POOL}U', f'#define CPL_PAD {PAD}U',
             f'#define CPL_WINDOWS {window_count()}U', f'#define CPL_LATE {late_count()}U',
             f'static const uint32_t CPL_LENGTHS[{len(LENGTHS)}] = {{{", ".join(map(str, LENGTHS))}}};',
             f'static const uint32_t CPL_POINTS[{len(POINTS)}] = {{{", ".join(map(str, POINTS))}}};']
    ctype = {'f32': 'float32_t', 'q7': 'q7_t', 'q15': 'q15_t', 'q31': 'q31_t', 'fast_q15': 'q15_t',
             'fast_q31': 'q31_t'}
    for kind in KINDS:
        for name, values in zip(('A', 'B'), p[kind]):
            if kind == 'f32':
                body = ', '.join(f'{v}.0f' for v in values)
            elif kind.endswith('q31'):
                body = ', '.join(f'(q31_t)0x{v & 0xFFFFFFFF:08X}' for v in values)
            else:
                body = ', '.join(map(str, values))
            lines.append(f'static const {ctype[kind]} CPL_{kind.upper()}_{name}[{len(values)}] = {{{body}}};')
    return '\n'.join(lines) + '\n'


SUMMARY = re.compile(r'FAIL: arm_conv_partial_(\w+) (\d+) of (\d+) windows, (\d+) late')


def control_verdict(log, replaced):
    """(ok, reason): each replaced kernel reports failures, all in late windows; nothing else fails or passes."""
    lines = [line.strip() for line in log.splitlines()]
    if any(line.startswith('PASS:') for line in lines):
        return False, 'a PASS line'
    seen = {}
    for line in lines:
        if not line.startswith('FAIL:'):
            continue
        match = SUMMARY.fullmatch(line)
        if not match or match[1] not in replaced or match[1] in seen:
            return False, f'unexpected line: {line}'
        seen[match[1]] = (int(match[2]), int(match[4]))
    for kind in sorted(replaced):
        failed, late_failed = seen.get(kind, (0, 0))
        if failed == 0 or failed != late_failed:
            return False, f'arm_conv_partial_{kind}: {failed} failures, {late_failed} of them late windows'
    return True, ''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True, help='CMSIS/Core directory')
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'Testing/cmake/target/corstone300_tests.ld')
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
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    replacements = {s.name: s.resolve() for s in args.source}
    unknown = set(replacements) - {Path(k).name for k in KERNELS}
    if unknown:
        parser.error(f'--source names not among the kernels: {sorted(unknown)}')
    missing = [str(p) for p in replacements.values() if not p.is_file()]
    if missing:
        parser.error(f'--source files not found: {missing}')
    sources = [replacements.get(Path(k).name, repo / 'Source' / k) for k in KERNELS]
    sources += [here / 'dsp_conv_partial_late_window.c', here / 'corstone300_console.c']
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    env = os.environ.copy()
    if args.fvp_root:
        root = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(root / p) for p in
            ('python/lib', 'fmtplib', 'models/Linux64_GCC-9.3')] + [env.get('LD_LIBRARY_PATH', '')])
        fvp = root / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        fvp = args.fvp.resolve()
    text = header(pools())
    failed = False
    for image, cpu in (BUILDS[1:2] if args.source else BUILDS):
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'conv_partial_cases.h').write_text(text)
        flags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                 '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                 f'-DCPL_IMAGE="{image}"']
        if 'clang' in Path(args.compiler).name:
            flags.insert(0, '--target=arm-none-eabihf')
        for inc in (build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                    device / 'Include'):
            flags.append('-I' + str(inc.resolve()))
        objects = []
        for source in sources:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'dsp_conv_partial_late_window.elf'
        subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *objects,
                        str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                        '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                        '-I' + str(device / 'Include'), '-L' + str(args.platform_linker.resolve().parent),
                        '-T' + str(args.platform_linker.resolve()), '--specs=nosys.specs',
                        '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
        cmd = [str(fvp), '-a', str(elf)]
        for setting in ('mps3_board.visualisation.disable-visualisation=1', 'mps3_board.uart0.out_file=-',
                        'mps3_board.uart0.unbuffered_output=1', 'mps3_board.uart0.shutdown_on_eot=1',
                        'mps3_board.uart0.shutdown_tag=EXITTHESIM'):
            cmd += ['-C', setting]
        for port in (0, 1, 2, 5):
            cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        # The UART shutdown path returns zero even when the test reports failure.
        if args.source:
            ok, why = control_verdict(log, {Path(n).stem.removeprefix('arm_conv_partial_') for n in replacements})
            print('negative control failed as expected' if ok else f'negative control did not fail as expected: {why}')
            failed |= not ok
        else:
            expected = (f'PASS: {len(KINDS) * (window_count() + len(LENGTHS) ** 2)} partial convolution calls '
                        f'({image})')
            if result.returncode or 'FAIL:' in log or expected not in [l.strip() for l in log.splitlines()]:
                failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
