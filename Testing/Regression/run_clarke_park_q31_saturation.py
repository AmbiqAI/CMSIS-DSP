#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check Q31 Clarke and Park transforms on Corstone-300 against Python arithmetic that saturates each sum once."""
import argparse
import itertools
import os
from pathlib import Path
import random
import shutil
import subprocess

MIN, MAX = -(1 << 31), (1 << 31) - 1
EDGES = (MIN, MIN + 1, -(1 << 30), -1, 0, 1, 1 << 30, MAX - 1, MAX)
COEFF = 0x49E69D16
POS_WRAP = ((1 << 31) << 30) // COEFF + 1
NEG_WRAP = -(((1 << 31) << 30) // COEFF + 1)


def clip(x):
    """Saturation to q31. As narrow: each product saturated before the sum (an earlier revision of #160)."""
    return max(MIN, min(MAX, x))


def wrap(x):
    """The upstream narrowing of a product: the (q31_t) cast, two's complement."""
    return (x + (1 << 31)) % (1 << 32) - (1 << 31)


def keep(x):
    """The header: each shifted product stays in q63_t."""
    return x


# The model of the header, shared with PatternGeneration/ControllerClarkePark.py. Each product is
# narrow((a * b) >> shift) and the sum or difference of two products is saturated to q31 once. narrow=keep is
# the header; narrow=wrap the upstream header, whose __QADD or __QSUB saturates the sum of the wrapped products.
# note(tag), when given, is called for each product out of the q31 range and each sum that saturates.


def _product(a, b, shift, narrow, note, tag):
    p = (a * b) >> shift
    if note and not MIN <= p <= MAX:
        note(tag + ' overflows')
    return narrow(p)


def _sat(x, note, tag):
    if note and not MIN <= x <= MAX:
        note(tag + ' saturates')
    return clip(x)


def clarke(a, b, narrow=keep, note=None):
    return a, _sat(_product(a, 0x24F34E8B, 30, narrow, note, 'clarke p1')
                   + _product(b, COEFF, 30, narrow, note, 'clarke p2'), note, 'clarke sum')


def inv_clarke(alpha, beta, narrow=keep, note=None):
    return alpha, _sat(_product(beta, 0x6ED9EBA1, 31, narrow, note, 'inv_clarke p2')
                       - _product(alpha, 0x40000000, 31, narrow, note, 'inv_clarke p1'), note, 'inv_clarke sum')


def _rotate(a, b, sine, cosine, ops, name, narrow, note):
    p1, p2 = (_product(a, cosine, 31, narrow, note, f'{name} p1'), _product(b, sine, 31, narrow, note, f'{name} p2'))
    p3, p4 = (_product(a, sine, 31, narrow, note, f'{name} p3'), _product(b, cosine, 31, narrow, note, f'{name} p4'))
    return (_sat(p1 + ops[0] * p2, note, f'{name} first'), _sat(p4 + ops[1] * p3, note, f'{name} second'))


def park(alpha, beta, sine, cosine, narrow=keep, note=None):
    return _rotate(alpha, beta, sine, cosine, (1, -1), 'park', narrow, note)


def inv_park(d, q, sine, cosine, narrow=keep, note=None):
    return _rotate(d, q, sine, cosine, (-1, 1), 'inv_park', narrow, note)


def reference(a, b, sine, cosine, narrow=keep):
    return (clarke(a, b, narrow) + inv_clarke(a, b, narrow) + park(a, b, sine, cosine, narrow)
            + inv_park(a, b, sine, cosine, narrow))


# (a, b, sine, cosine) where one product of an output leaves the q31 range and the sum fits: Clarke, Park d,
# Park q, inverse Park alpha, inverse Park beta. Saturating the product first would change the output.
CANCELLATION = ((-(1 << 30), MAX, 0, 0), (MIN, -(1 << 30), 1 << 30, MIN), (MIN, 1 << 30, MIN, 2),
                (MIN, 1 << 30, 1 << 30, MIN), (MIN, -(1 << 30), MIN, 1 << 30))


def cases():
    result = list(itertools.product(EDGES, repeat=4))
    result.extend(CANCELLATION)
    for boundary in (POS_WRAP, NEG_WRAP):
        for b in (boundary - 1, boundary, boundary + 1):
            for a in EDGES:
                result.append((a, b, 0, 0))
    rng = random.Random(3003)
    result.extend(tuple(rng.randint(MIN, MAX) for _ in range(4)) for _ in range(1024))
    return result


def header(vectors):
    rows = []
    for case in vectors:
        def q31(values):
            return ', '.join(f'(q31_t)0x{x & 0xffffffff:08x}u' for x in values)
        rows.append('    {' + q31(case) + ', {' + q31(reference(*case)) + '}}')
    return ('typedef struct { q31_t a, b, sine, cosine, expected[8]; } transform_case;\n'
            f'#define CASE_COUNT {len(rows)}u\n'
            'static const transform_case CASES[CASE_COUNT] = {\n' + ',\n'.join(rows) + '\n};\n')


def verdict(log, status, control, expected):
    if status:
        return False
    if control:
        failures = [line for line in log.splitlines() if 'FAIL:' in line]
        names = ('arm_clarke_q31', 'arm_park_q31', 'arm_inv_park_q31')
        return (len(failures) == len(names)
                and all(any(f'FAIL: {name} case 0:' in line for line in failures) for name in names)
                and 'PASS:' not in log)
    return 'FAIL:' not in log and expected in log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True)
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'Testing/cmake/target/corstone300_tests.ld')
    fvp = parser.add_mutually_exclusive_group(required=True)
    fvp.add_argument('--fvp-root', type=Path)
    fvp.add_argument('--fvp', type=Path)
    parser.add_argument('--compiler', default='arm-none-eabi-gcc')
    parser.add_argument('--linker', default='arm-none-eabi-gcc')
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, help='Upstream controller_functions.h (negative control)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    vectors = cases()
    env = os.environ.copy()
    if args.fvp_root:
        root = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(root / x) for x in
                                          ('python/lib', 'fmtplib', 'models/Linux64_GCC-9.3')]
                                         + [env.get('LD_LIBRARY_PATH', '')])
        model = root / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model = args.fvp.resolve()
    for name in ('dsp', 'scalar'):
        build = args.build_dir.resolve() / name
        (build / 'dsp').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.source or repo / 'Include/dsp/controller_functions.h',
                        build / 'dsp/controller_functions.h')
        (build / 'clarke_park_cases.h').write_text(header(vectors))
        flags = ['-mcpu=cortex-m55+nomve', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                 '-ffunction-sections', '-fdata-sections', '-DARMCM55']
        if name == 'scalar':
            flags.append('-D__GNUC_PYTHON__')
        if 'clang' in Path(args.compiler).name:
            flags.insert(0, '--target=arm-none-eabihf')
        flags += ['-I' + str(p.resolve()) for p in (build, repo / 'Include', repo / 'PrivateInclude',
                                                      args.cmsis_core / 'Include', device / 'Include')]
        objects = []
        for source in (here / 'clarke_park_q31_saturation.c', here / 'corstone300_console.c'):
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'clarke_park_q31_saturation.elf'
        subprocess.run([args.linker, '-mcpu=cortex-m55+nomve', '-mthumb', '-mfloat-abi=hard', *objects,
                        str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                        '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                        '-I' + str(device / 'Include'), '-L' + str(args.platform_linker.resolve().parent),
                        '-T' + str(args.platform_linker.resolve()), '--specs=nosys.specs',
                        '-Wl,--gc-sections', '-o', str(elf)], check=True)
        cmd = [str(model), '-a', str(elf)]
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
        expected = f'PASS: {4 * len(vectors)} Q31 Clarke and Park cases'
        if not verdict(log, result.returncode, bool(args.source), expected):
            raise SystemExit(1)
        if args.source:
            print(f'negative control failed as expected ({name})')


if __name__ == '__main__':
    main()
