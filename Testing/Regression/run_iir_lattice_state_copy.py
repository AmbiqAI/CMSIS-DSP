#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare the Q15 and Q31 IIR lattice outputs and state over consecutive calls against plain C on Corstone-300."""
import argparse
import itertools
import os
from pathlib import Path
import random
import subprocess

STAGES = (1, 2, 3, 4, 5, 8, 9)
BLOCKS = (1, 2, 3, 4, 5, 7)
KINDS = ('random', 'edge', 'scaled')
CALLS = 3
TYPES = ('q15', 'q31')
# image, cpu, ARM_MATH_DSP, ARM_MATH_LOOPUNROLL
BUILDS = (('dsp_unroll', 'cortex-m55+nomve', 1, 1),
          ('dsp', 'cortex-m55+nomve', 1, 0),
          ('plain_c', 'cortex-m55+nomve+nodsp', 0, 0))
SOURCES = {t: f'arm_iir_lattice_{t}.c' for t in TYPES}
# The ladder coefficients of the q31 cases stay within 2^27 so that the 64-bit accumulator of up to ten
# products cannot wrap; the reflection coefficients, the input and the state take the full range.
V31 = 1 << 27
EDGES = {'q15': (-32768, -32767, -1, 0, 1, 32767),
         'q31': (-(1 << 31), -(1 << 31) + 1, -1, 0, 1, (1 << 31) - 1)}
V_EDGES = {'q15': EDGES['q15'], 'q31': (-V31, -1, 0, 1, V31 - 1)}


def sat(x, bits):
    return max(-(1 << (bits - 1)), min((1 << (bits - 1)) - 1, x))


def wrap32(x):
    return ((x + (1 << 31)) & 0xffffffff) - (1 << 31)


def lattice(kind, k, v, state, x, copy=None):
    """One call of the plain C path; copy is the number of state entries moved back (numStages)."""
    ns, bs = len(k), len(x)
    st = list(state)
    out = []
    for n in range(bs):
        f, acc = x[n], 0
        for m in range(ns):
            g = st[n + m]
            if kind == 'q15':
                f = sat(f - ((g * k[m]) >> 15), 16)
                g = sat(((f * k[m]) >> 15) + g, 16)
            else:
                f = sat(f - wrap32((g * k[m]) >> 31), 32)
                g = sat(g + wrap32((f * k[m]) >> 31), 32)
            acc += g * v[m]
            st[n + m] = g
        acc += f * v[ns]
        assert -(1 << 63) <= acc < (1 << 63)
        st[n + ns] = f
        out.append(sat(acc >> 15, 16) if kind == 'q15' else wrap32(acc >> 31))
    copy = ns if copy is None else copy
    st[:copy] = st[bs:bs + copy]
    return out, st


def cases(kind):
    rng = random.Random(f'iir_lattice_state_copy {kind}')
    full = EDGES[kind][0], EDGES[kind][-1]
    vrange = (-32768, 32767) if kind == 'q15' else (-V31, V31 - 1)
    small = (1 << 14) if kind == 'q15' else (1 << 30)
    rows = []
    for ns, bs, data in itertools.product(STAGES, BLOCKS, KINDS):
        if data == 'random':
            def pick(n, lo_hi=full):
                return [rng.randint(*lo_hi) for _ in range(n)]
            k, v, s, x = pick(ns), pick(ns + 1, vrange), pick(ns + bs), pick(CALLS * bs)
        elif data == 'edge':
            def pick(n, values=EDGES[kind]):
                return [rng.choice(values) for _ in range(n)]
            k, v, s, x = pick(ns), pick(ns + 1, V_EDGES[kind]), pick(ns + bs), pick(CALLS * bs)
        else:
            def pick(n, lim):
                return [rng.randint(-lim, lim - 1) for _ in range(n)]
            k, v = pick(ns, small), pick(ns + 1, small if kind == 'q15' else V31 >> 1)
            s, x = pick(ns + bs, small >> 1), pick(CALLS * bs, small >> 1)
        rows.append((ns, bs, k, v, s, x))
    return rows


def expected(kind, row, copy=None):
    """Outputs and the whole state buffer after each call, for one instance called CALLS times."""
    ns, bs, k, v, state, x = row
    outs, states = [], []
    for n in range(CALLS):
        out, state = lattice(kind, k, v, state, x[n * bs:(n + 1) * bs], copy)
        outs += out
        states.append(state)
    return outs, states


def first_failure(kind, index, row, copy):
    """The line the image prints for a case when the kernel moves back copy entries, or None."""
    ns, bs = row[:2]
    want, want_states = expected(kind, row)
    got, got_states = expected(kind, row, copy)
    for n in range(CALLS):
        for j in range(bs):
            if got[n * bs + j] != want[n * bs + j]:
                return (f'FAIL: {kind} case={index} stages={ns} block={bs} call={n} out={j} '
                        f'got={got[n * bs + j]} expected={want[n * bs + j]}')
        for j in range(ns + bs):
            if got_states[n][j] != want_states[n][j]:
                return (f'FAIL: {kind} case={index} stages={ns} block={bs} call={n} state={j} '
                        f'got={got_states[n][j]} expected={want_states[n][j]}')
    return None


def upstream_failures(kinds):
    """The FAIL lines of the non-unrolled DSP image built with the upstream kernels of the given types."""
    lines = []
    for kind in TYPES:
        if kind in kinds:
            for i, row in enumerate(cases(kind)):
                line = first_failure(kind, i, row, row[0] - 1)
                if line:
                    lines.append(line)
    return lines


def lit(value):
    return f'({value + 1} - 1)' if value == -(1 << 31) else str(value)


def header():
    text = []
    for kind in TYPES:
        rows, data, table = cases(kind), [], []
        for row in rows:
            ns, bs, k, v, s, x = row
            outs, states = expected(kind, row)
            table.append(f'    {{{ns}, {bs}, {len(data)}U}},')
            data += k + v + s + x + outs + [e for st in states for e in st]
        name = kind.upper()
        text.append(f'#define {name}_CASE_COUNT {len(rows)}U\n'
                    f'static const lattice_case_t {name}_CASES[{name}_CASE_COUNT] = {{\n' + '\n'.join(table) + '\n};\n'
                    f'static const {kind}_t {name}_DATA[{len(data)}] = {{\n'
                    + '\n'.join('    ' + ', '.join(lit(e) for e in data[i:i + 12]) + ','
                                for i in range(0, len(data), 12)) + '\n};\n')
    return '\n'.join(text)


def verdict(image, log, returncode, controlled=()):
    """True when an image's log is what it must be: a PASS line, or with upstream kernels in the
    non-unrolled DSP image exactly the failures the model of the upstream copy gives."""
    lines = [line.strip() for line in log.splitlines()]
    count = len(cases('q15'))
    passed = f'PASS: {count} q15 and {count} q31 IIR lattice cases, {CALLS} calls each ({image})'
    if returncode:
        return False
    if controlled and image == 'dsp':
        want = upstream_failures(controlled)
        fails = [line for line in lines if line.startswith('FAIL:')]
        return bool(want) and fails == want + [f'FAIL: {len(want)} IIR lattice cases (dsp)']
    return passed in lines and not any(line.startswith('FAIL:') for line in lines)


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
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='upstream arm_iir_lattice_q15.c or arm_iir_lattice_q31.c (negative control)')
    args = parser.parse_args(argv)
    sources = {}
    for source in args.source:
        kind = next((t for t, name in SOURCES.items() if source.name == name), None)
        if kind is None or kind in sources or not source.is_file():
            parser.error('--source must be an existing arm_iir_lattice_q15.c or arm_iir_lattice_q31.c, each once')
        sources[kind] = source.resolve()
    repo = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    cases_header = header()
    env = os.environ.copy()
    if args.fvp_root:
        root = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(root / p) for p in
            ('python/lib', 'fmtplib', 'models/Linux64_GCC-9.3')] + [env.get('LD_LIBRARY_PATH', '')])
        fvp = root / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        fvp = args.fvp.resolve()
    failed = False
    for image, cpu, dsp, unroll in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'iir_lattice_cases.h').write_text(cases_header)
        flags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                 '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                 f'-DLATTICE_EXPECT_DSP={dsp}', f'-DLATTICE_EXPECT_UNROLL={unroll}', f'-DLATTICE_IMAGE="{image}"']
        if unroll:
            flags.append('-DARM_MATH_LOOPUNROLL')
        if 'clang' in Path(args.compiler).name:
            flags.insert(0, '--target=arm-none-eabihf')
        for inc in (build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                    device / 'Include'):
            flags.append('-I' + str(inc.resolve()))
        fi = repo / 'Source/FilteringFunctions'
        objects = []
        for source in (sources.get('q15', fi / SOURCES['q15']), sources.get('q31', fi / SOURCES['q31']),
                       fi / 'arm_iir_lattice_init_q15.c', fi / 'arm_iir_lattice_init_q31.c',
                       here / 'iir_lattice_state_copy.c', here / 'corstone300_console.c'):
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *flags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'iir_lattice_state_copy.elf'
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
        if verdict(image, log, result.returncode, tuple(sources)):
            if sources and image == 'dsp':
                print('negative control failed as the model of the upstream state copy gives')
        else:
            if sources and image == 'dsp':
                print('negative control did not fail as the model of the upstream state copy gives')
            failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
