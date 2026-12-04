#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check Q31 sine and cosine against a Python integer model on Corstone-300.

Both cortex-m55 and cortex-m55+nomve images run the same plain C kernel.
An upstream copy passed with --source must fail the overflow cases.
"""
import argparse
import math
import os
from pathlib import Path
import random
import re
import subprocess

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
KERNEL = 'Source/ControllerFunctions/arm_sin_cos_q31.c'
MIN, MAX = -2**31, 2**31 - 1
STEP = 1 << 23
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))


def table():
    text = (REPO / 'Source/CommonTables/arm_common_tables.c').read_text()
    body = re.search(r'const q31_t sinTable_q31\[[^]]+\][^{]*\{([^}]*)\}', text).group(1)
    values = [MIN if x.strip() == '(q31_t)0x80000000' else int(x.strip().removesuffix('L'))
              for x in body.split(',') if x.strip()]
    assert len(values) == 513
    return values


def signed32(x):
    return (x + 2**31) % 2**32 - 2**31


def cases(values):
    rng = random.Random(153)
    result = {MIN, MAX, 0, signed32(0xC0300000)}
    for boundary in (0, 1 << 30, 2 << 30, 3 << 30):
        result.update(signed32(boundary + d) for d in (-1, 0, 1))
    for i in range(512):
        if MIN in values[i:i + 2]:
            result.update(signed32(i * STEP + f) for f in
                          [0, 1, STEP - 1] + [j * STEP // 256 for j in range(257) if j < 256])
    result.update(rng.randint(MIN, MAX) for _ in range(4096))
    return sorted(result)


def interpolate(f1, f2, d1, d2, fract):
    dn = 0x1921FB5
    df = f2 - f1
    temp = dn * (d1 + d2) - (df << 32)
    temp = fract * (temp >> 31)
    temp += (3 * df << 31) - (d2 + (d1 << 1)) * dn
    temp = fract * (temp >> 31)
    temp += d1 * dn
    temp = fract * (temp >> 31)
    return max(MIN, min(MAX, (temp >> 31) + f1))


def sin_cos(theta, values):
    index = (theta & 0xFFFFFFFF) >> 23
    cos_index = (index + 128) & 511
    fract = (theta & (STEP - 1)) << 8
    sine = interpolate(values[index], values[index + 1], values[cos_index], values[cos_index + 1], fract)
    cosine = interpolate(values[cos_index], values[cos_index + 1], -values[index], -values[index + 1], fract)
    return sine, cosine


def header(thetas, values):
    rows = []
    for theta in thetas:
        sine, cosine = sin_cos(theta, values)
        rows.append('    { (q31_t)0x%08X, (q31_t)0x%08X, (q31_t)0x%08X },' %
                    (theta & 0xFFFFFFFF, sine & 0xFFFFFFFF, cosine & 0xFFFFFFFF))
    return 'static const sin_cos_case_t CASES[] = {\n' + '\n'.join(rows) + '\n};\n'


def verdict(log, returncode, image, count, control):
    expected = f'PASS: {count} sin_cos_q31 cases ({image})'
    if control:
        summary = rf'^FAIL: [1-9]\d* of {count} sin_cos_q31 cases \({image}\)\r?$'
        return (not returncode and bool(re.search(r'^FAIL: overflow theta=', log, re.MULTILINE))
                and bool(re.search(summary, log, re.MULTILINE)) and 'PASS:' not in log)
    return not returncode and 'FAIL:' not in log and expected in log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True)
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path, default=REPO / 'Testing/cmake/target/corstone300_tests.ld')
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument('--fvp-root', type=Path)
    model.add_argument('--fvp', type=Path)
    parser.add_argument('--compiler', default='arm-none-eabi-gcc')
    parser.add_argument('--linker', default='arm-none-eabi-gcc')
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, help='Upstream arm_sin_cos_q31.c (negative control)')
    args = parser.parse_args()
    if args.source and (args.source.name != Path(KERNEL).name or not args.source.is_file()):
        parser.error('--source must be an existing copy of arm_sin_cos_q31.c')
    values = table()
    thetas = cases(values)
    # Cubic Hermite error <= h^4/384 plus 16 Q31 LSBs for table and arithmetic quantization.
    bound = (2 * math.pi / 512)**4 / 384 + 16 / 2**31
    for theta in thetas:
        index = (theta & 0xFFFFFFFF) >> 23
        if MIN in values[index:index + 2]:
            assert abs(sin_cos(theta, values)[1] / 2**31 - math.cos(theta * math.pi / 2**31)) <= bound
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    sources = [args.source.resolve() if args.source else REPO / KERNEL,
               REPO / 'Source/CommonTables/arm_common_tables.c',
               HERE / 'mve_sin_cos_q31.c', HERE / 'corstone300_console.c']
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        executable = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        executable = args.fvp.resolve()
    success = True
    for image, cpu in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'sin_cos_q31_cases.h').write_text(header(thetas, values))
        flags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                 '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                 f'-DSIN_COS_IMAGE="{image}"']
        if 'clang' in Path(args.compiler).name:
            flags.insert(0, '--target=arm-none-eabihf')
        for include in (build, REPO / 'Include', REPO / 'PrivateInclude', args.cmsis_core / 'Include',
                        device / 'Include'):
            flags.append('-I' + str(include.resolve()))
        objects = []
        for source in sources:
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_sin_cos_q31.elf'
        subprocess.run([args.linker, f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', *objects,
                        str(device / 'Source/startup_ARMCM55.c'), str(device / 'Source/system_ARMCM55.c'),
                        '-DARMCM55', '-I' + str(args.cmsis_core.resolve() / 'Include'),
                        '-I' + str(device / 'Include'), '-L' + str(args.platform_linker.resolve().parent),
                        '-T' + str(args.platform_linker.resolve()), '--specs=nosys.specs',
                        '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
        cmd = [str(executable), '-a', str(elf)]
        for setting in ('mps3_board.visualisation.disable-visualisation=1', 'mps3_board.uart0.out_file=-',
                        'mps3_board.uart0.unbuffered_output=1', 'mps3_board.uart0.shutdown_on_eot=1',
                        'mps3_board.uart0.shutdown_tag=EXITTHESIM'):
            cmd += ['-C', setting]
        for port in (0, 1, 2, 5):
            cmd += ['-C', f'mps3_board.telnetterminal{port}.start_telnet=0']
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        if not verdict(log, result.returncode, image, len(thetas), bool(args.source)):
            print(f'{image}: expected {"overflow failure" if args.source else "pass"} not observed')
            success = False
        elif args.source:
            print(f'{image}: negative control failed as expected')
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
