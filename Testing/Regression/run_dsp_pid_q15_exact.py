#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare Q15 PID sequences and reset against plain C on Corstone-300."""
import argparse
import itertools
import os
from pathlib import Path
import random
import subprocess

MIN, MAX = -32768, 32767
BUILDS = (('dsp', 'cortex-m55+nomve', 1, ()),
          ('dsp_aligned', 'cortex-m55+nomve', 1, ('-mno-unaligned-access',)),
          ('dsp_be_packing', 'cortex-m55+nomve', 1, ('-mno-unaligned-access', '-DARM_MATH_BIG_ENDIAN')),
          ('plain_c', 'cortex-m55+nomve+nodsp', 0, ()))


def step(gains, state, sample):
    a0, a1, a2 = gains
    x1, x2, y1 = state
    acc = a0 * sample + a1 * x1 + a2 * x2 + y1 * (1 << 15)
    out = max(MIN, min(MAX, acc >> 15))
    return out, (sample, x1, out)


def cases():
    rows = [((-1, 0, 0), (0, 0, 0), (-32767, -1, 1, 0, -32767))]
    for gains in itertools.product((-32768, -1, 0, 1, 32767), repeat=3):
        for sample in (-32768, -1, 0, 1, 32767):
            rows.append((gains, (32767, -32768, 1), (sample, -1, 32767, -32768, sample)))
    rng = random.Random(20261203)
    for _ in range(512):
        rows.append((tuple(rng.randint(MIN, MAX) for _ in range(3)),
                     tuple(rng.randint(MIN, MAX) for _ in range(3)),
                     tuple(rng.randint(MIN, MAX) for _ in range(5))))
    return rows


def expected(gains, state, inputs):
    outputs, states = [], []
    for n, sample in enumerate(inputs):
        if n == 4:
            state = (0, 0, 0)
        out, state = step(gains, state, sample)
        outputs.append(out)
        states.append(state)
    return outputs, states


def header(rows):
    def array(values):
        return '{' + ', '.join(str(v) for v in values) + '}'

    lines = []
    for gains, state, inputs in rows:
        outputs, states = expected(gains, state, inputs)
        lines.append('    {' + ', '.join((array(gains), array(state), array(inputs), array(outputs),
                                           '{' + ', '.join(array(s) for s in states) + '}')) + '},')
    return (f'#define PID_CASE_COUNT {len(rows)}U\nstatic const pid_case_t PID_CASES[PID_CASE_COUNT] = {{\n'
            + '\n'.join(lines) + '\n};\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True)
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'Testing/cmake/target/corstone300_tests.ld')
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument('--fvp-root', type=Path)
    model.add_argument('--fvp', type=Path)
    parser.add_argument('--compiler', default='arm-none-eabi-gcc')
    parser.add_argument('--linker', default='arm-none-eabi-gcc')
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, help='upstream controller_functions.h (negative control)')
    args = parser.parse_args(argv)
    if args.source and (args.source.name != 'controller_functions.h' or not args.source.is_file()):
        parser.error('--source must be an existing controller_functions.h')
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    rows = cases()
    env = os.environ.copy()
    if args.fvp_root:
        root = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(root / p) for p in
            ('python/lib', 'fmtplib', 'models/Linux64_GCC-9.3')] + [env.get('LD_LIBRARY_PATH', '')])
        fvp = root / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        fvp = args.fvp.resolve()
    failed = False
    for image, cpu, dsp, extra_flags in (BUILDS[:1] if args.source else BUILDS):
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'pid_q15_cases.h').write_text(header(rows))
        if args.source:
            (build / 'dsp').mkdir(exist_ok=True)
            (build / 'dsp/controller_functions.h').write_bytes(args.source.read_bytes())
        else:
            (build / 'dsp/controller_functions.h').unlink(missing_ok=True)
        flags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                 '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                 f'-DPID_EXPECT_DSP={dsp}']
        flags.extend(extra_flags)
        if 'clang' in Path(args.compiler).name:
            flags.insert(0, '--target=arm-none-eabihf')
        for inc in (build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                    device / 'Include'):
            flags.append('-I' + str(inc.resolve()))
        objects = []
        for source in (repo / 'Source/ControllerFunctions/arm_pid_reset_q15.c',
                       here / 'dsp_pid_q15_exact.c', here / 'corstone300_console.c'):
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'dsp_pid_q15_exact.elf'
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log)
        lines = [line.strip() for line in log.splitlines()]
        if args.source:
            if (result.returncode or 'FAIL: case=0 call=0 got=1 expected=0' not in lines
                    or 'FAIL: PID Q15 exactness (dsp)' not in lines or 'PASS:' in log):
                print('negative control did not fail on the both-negative case')
                failed = True
            else:
                print('negative control failed as expected')
        elif (result.returncode or 'FAIL:' in log or
              f'PASS: {len(rows)} PID Q15 exactness cases ({"dsp" if dsp else "plain C"})' not in lines):
            failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
