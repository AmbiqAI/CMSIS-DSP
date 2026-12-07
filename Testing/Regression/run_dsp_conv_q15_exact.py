#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the Q15 convolution and correlation exactness regression on Corstone-300 (M55).

arm_conv_q15, arm_correlate_q15 and arm_conv_partial_q15 are compared with their plain C arithmetic: each product
is added exactly into a 64-bit sum, which is shifted right by 15 and saturated to 16 bits. The image computes the
sum from the definition, for every pair of LENGTHS and, for the partial convolution, every firstIndex and the
numPoints of POINTS that fit; outputs past the result must stay untouched, and the correlation's zero padding
zero. Each pair runs on four input pools: full range, negative only, the EDGES, and REPRODUCER (-1 and -32767,
whose product is one below 0.5 LSB). Three images are built: Helium (-mcpu=cortex-m55), DSP (+nomve) and plain C
(+nomve+nodsp); each must pass. For the negative control pass upstream kernels through --source; the DSP image
must then report reproducer-pool failures for each replaced kernel.
"""
import argparse
import os
import random
import re
import subprocess
from pathlib import Path

FI = 'FilteringFunctions/'
NAMES = ('conv', 'correlate', 'conv_partial')
KERNELS = [FI + f'arm_{k}_q15.c' for k in NAMES]
LENGTHS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 17)
POINTS = (1, 2, 3, 5)
POOL = max(LENGTHS)
EDGES = (-32768, -32767, -16384, -2, -1, 0, 1, 2, 16384, 32767)
POOLS = ('full', 'negative', 'edges', 'reproducer')
BUILDS = (('helium', 'cortex-m55'), ('dsp', 'cortex-m55+nomve'), ('plain_c', 'cortex-m55+nomve+nodsp'))


def windows(a, b):
    full = a + b - 1
    return [(first, n) for first in range(full)
            for n in sorted({p for p in POINTS if first + p <= full} | {full - first})]


def calls_per_pool():
    pairs = len(LENGTHS) ** 2
    return {'conv': pairs, 'correlate': pairs,
            'conv_partial': sum(len(windows(a, b)) for a in LENGTHS for b in LENGTHS)}


def pools():
    rng = random.Random(20261208)
    return {
        'full': ([rng.randint(-32768, 32767) for _ in range(POOL)], [rng.randint(-32768, 32767) for _ in range(POOL)]),
        'negative': ([rng.randint(-32768, -1) for _ in range(POOL)], [rng.randint(-32768, -1) for _ in range(POOL)]),
        'edges': ([rng.choice(EDGES) for _ in range(POOL)], [rng.choice(EDGES) for _ in range(POOL)]),
        'reproducer': ([-1] * POOL, [-32767] * POOL),
    }


def header(p):
    lines = [f'#define CQ_POOL {POOL}U', f'#define CQ_POOLS {len(POOLS)}U',
             f'static const uint32_t CQ_LENGTHS[{len(LENGTHS)}] = {{{", ".join(map(str, LENGTHS))}}};',
             f'static const uint32_t CQ_POINTS[{len(POINTS)}] = {{{", ".join(map(str, POINTS))}}};',
             f'static const char *const CQ_POOL_NAMES[{len(POOLS)}] = {{{", ".join(f"{chr(34)}{n}{chr(34)}" for n in POOLS)}}};']
    for name, idx in (('A', 0), ('B', 1)):
        rows = ',\n'.join('    {' + ', '.join(map(str, p[pool][idx])) + '}' for pool in POOLS)
        lines.append(f'static const q15_t CQ_{name}[{len(POOLS)}][{POOL}] = {{\n{rows}\n}};')
    counts = calls_per_pool()
    lines.append(f'static const uint32_t CQ_CALLS[3] = {{{", ".join(str(counts[k]) for k in NAMES)}}};')
    return '\n'.join(lines) + '\n'


def total_calls():
    return len(POOLS) * sum(calls_per_pool().values())


SUMMARY = re.compile(r'FAIL: arm_(\w+)_q15 (\w+) (\d+) of (\d+) calls')


def control_verdict(log, replaced):
    """(ok, reason): every replaced kernel fails on the reproducer pool; no other kernel fails, nothing passes."""
    lines = [line.strip() for line in log.splitlines()]
    if any(line.startswith('PASS:') for line in lines):
        return False, 'a PASS line'
    reproduced = set()
    for line in lines:
        if not line.startswith('FAIL:'):
            continue
        match = SUMMARY.fullmatch(line)
        if not match or match[1] not in replaced or match[2] not in POOLS:
            return False, f'unexpected line: {line}'
        if match[2] == 'reproducer' and int(match[3]) > 0:
            reproduced.add(match[1])
    missing = sorted(set(replaced) - reproduced)
    return (False, f'no reproducer failure for {missing}') if missing else (True, '')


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
    sources += [here / 'dsp_conv_q15_exact.c', here / 'corstone300_console.c']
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
    # The defect is in the DSP path, so a negative control builds only that image.
    for image, cpu in (BUILDS[1:2] if args.source else BUILDS):
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'conv_q15_cases.h').write_text(text)
        flags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                 '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                 f'-DCQ_IMAGE="{image}"']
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
        elf = build / 'dsp_conv_q15_exact.elf'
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
            ok, why = control_verdict(log, {Path(n).stem[len('arm_'):-len('_q15')] for n in replacements})
            print('negative control failed as expected' if ok else f'negative control did not fail as expected: {why}')
            failed |= not ok
        else:
            expected = f'PASS: {total_calls()} Q15 convolution and correlation calls ({image})'
            if result.returncode or 'FAIL:' in log or expected not in [l.strip() for l in log.splitlines()]:
                failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
