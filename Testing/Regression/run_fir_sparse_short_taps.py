#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the sparse FIR short-filter regression (fir_sparse_short_taps.c) on Corstone-300 (M55).

Five images: plain C with and without loop unrolling, the DSP extension with loop unrolling, and Helium with and
without loop unrolling. Each runs arm_fir_sparse_f32, _q31, _q15 and _q7 with 0 to 4 taps, three calls per instance,
against the plain C model below, and prints PASS. For the negative control, pass upstream arm_fir_sparse_<type>.c
files through --source: in every image each 0- and 1-tap case of a replaced kernel must read past the guarded
coefficients or tap delays, and no other case may fail.
"""
import argparse
import itertools
import os
import random
import struct
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TYPES = ('f32', 'q31', 'q15', 'q7')
KERNELS = {f'arm_fir_sparse_{t}.c': t for t in TYPES}
TAPS = (0, 1, 2, 3, 4)
BLOCKS = (1, 2, 3, 4, 5, 7, 8, 9, 16, 17)
KINDS = ('random', 'edge')
CALLS = 3
MAX_DELAY = 12
BITS = {'q31': 32, 'q15': 16, 'q7': 8}
# image, cpu, ARM_MATH_LOOPUNROLL
BUILDS = (('plain_c', 'cortex-m55+nomve+nodsp', 0),
          ('plain_c_unroll', 'cortex-m55+nomve+nodsp', 1),
          ('dsp_unroll', 'cortex-m55+nomve', 1),
          ('helium', 'cortex-m55', 0),
          ('helium_unroll', 'cortex-m55', 1))


def wrap32(x):
    return ((x + (1 << 31)) & 0xffffffff) - (1 << 31)


def sat(x, bits):
    return max(-(1 << (bits - 1)), min((1 << (bits - 1)) - 1, x))


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def edges(kind):
    if kind == 'f32':
        return (-1.0, -0.5, -2.0 ** -24, 0.0, 2.0 ** -24, 0.5, 1.0 - 2.0 ** -24)
    lo, hi = -(1 << (BITS[kind] - 1)), (1 << (BITS[kind] - 1)) - 1
    return (lo, lo + 1, -1, 0, 1, hi)


def model(kind, coefs, delays, x):
    """Outputs of the plain C kernel for the input stream x, from a cleared state."""
    out = []
    for n in range(len(x)):
        terms = [(x[n - d] if n - d >= 0 else 0) * c for c, d in zip(coefs, delays)]
        if kind == 'f32':
            acc = f32(terms[0])
            for t in terms[1:]:
                acc = f32(acc + f32(t))
            if len(terms) > 1:
                assert acc == sum(terms), 'multi-tap f32 cases must be exact'
            out.append(acc)
        elif kind == 'q31':
            acc = wrap32(terms[0] >> 32)
            for t in terms[1:]:
                acc = wrap32(acc + (t >> 32))
            out.append(wrap32(acc << 1))
        else:
            acc = sum(terms)
            assert -(1 << 31) <= acc < (1 << 31)
            out.append(sat(acc >> (15 if kind == 'q15' else 7), BITS[kind]))
    return out


def draw(rng, kind, data, n, taps):
    """n values; multi-tap values are kept where the sum cannot overflow (q15) or round (f32)."""
    if data == 'edge':
        return [rng.choice(edges(kind)) for _ in range(n)]
    if kind == 'f32':
        if taps > 1:
            return [rng.randint(-64, 64) / 64.0 for _ in range(n)]
        return [f32(rng.uniform(-1.0, 1.0)) for _ in range(n)]
    lo, hi = edges(kind)[0], edges(kind)[-1]
    return [rng.randint(lo, hi) for _ in range(n)]


def cases(kind):
    rng = random.Random(f'fir_sparse_short_taps {kind}')
    rows = []
    for taps, block, data in itertools.product(TAPS, BLOCKS, KINDS):
        if data == 'edge' and kind == 'f32' and taps > 1:
            data = 'random'
        delays = [MAX_DELAY if i == 0 and block % 2 else rng.randint(0, MAX_DELAY) for i in range(taps)]
        coefs = draw(rng, kind, data, taps, taps)
        if kind == 'q15' and taps > 1:
            coefs = [max(-(1 << 13), min(1 << 13, c)) for c in coefs]
        x = draw(rng, kind, data, CALLS * block, taps)
        y = model(kind, coefs, delays, x) if taps else []
        rows.append((taps, block, delays, coefs, x, y))
    return rows


def failures(kind):
    """The FAIL lines an image prints for the kind when its kernel is the upstream one."""
    return [f'FAIL: {kind} case={i} taps={row[0]} block={row[1]} call=0 read past the coefficients or delays'
            for i, row in enumerate(cases(kind)) if row[0] <= 1]


def lit(kind, value):
    if kind == 'f32':
        return float(value).hex() + 'f'
    return f'({value + 1} - 1)' if value == -(1 << 31) else str(value)


def header():
    ctype = {'f32': 'float32_t', 'q31': 'q31_t', 'q15': 'q15_t', 'q7': 'q7_t'}
    delays, text = [], []
    for kind in TYPES:
        table, data = [], []
        rows = cases(kind)
        for taps, block, d, coefs, x, y in rows:
            table.append(f'    {{{taps}U, {block}U, {len(data)}U, {len(delays)}U}},')
            data += coefs + x + y
            delays += d
        name = kind.upper()
        text.append(f'#define {name}_CASE_COUNT {len(rows)}U\n'
                    f'static const sparse_case_t {name}_CASES[{name}_CASE_COUNT] = {{\n' + '\n'.join(table) + '\n};\n'
                    f'static const {ctype[kind]} {name}_DATA[{len(data)}] = {{\n'
                    + '\n'.join('    ' + ', '.join(lit(kind, e) for e in data[i:i + 8]) + ','
                                for i in range(0, len(data), 8)) + '\n};\n')
    text.insert(0, f'static const int32_t DELAYS[{len(delays)}] = {{\n'
                + '\n'.join('    ' + ', '.join(str(e) for e in delays[i:i + 16]) + ','
                            for i in range(0, len(delays), 16)) + '\n};\n')
    return '\n'.join(text)


def expected(image, replaced):
    """The result lines of an image whose kernels of the types in replaced are the upstream ones."""
    lines = [line for kind in TYPES if kind in replaced for line in failures(kind)]
    if lines:
        return lines + [f'FAIL: {len(lines)} sparse FIR cases ({image})']
    count = sum(len(cases(kind)) for kind in TYPES)
    return [f'PASS: {count} sparse FIR cases, {CALLS} calls each ({image})']


def verdict(image, log, returncode, replaced=()):
    lines = [line.strip() for line in log.splitlines() if 'PASS:' in line or 'FAIL:' in line]
    want = expected(image, replaced)
    return returncode == 0 and lines == want


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmsis-core', type=Path, required=True, help='CMSIS/Core directory')
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--platform-linker', type=Path, default=REPO / 'Testing/cmake/target/corstone300_tests.ld',
                        help='Linker script (default: the Corstone-300 layout of Testing/cmake/target)')
    model_exe = parser.add_mutually_exclusive_group(required=True)
    model_exe.add_argument('--fvp-root', type=Path, help='Corstone-300 model package root')
    model_exe.add_argument('--fvp', type=Path, help='FVP_Corstone_SSE-300_Ethos-U55 executable (instead of --fvp-root)')
    parser.add_argument('--compiler', default='arm-none-eabi-gcc',
                        help='arm-none-eabi-gcc, or an ATfE clang (compiles with --target=arm-none-eabihf)')
    parser.add_argument('--linker', default='arm-none-eabi-gcc', help='Arm GNU driver used to link')
    parser.add_argument('--opt', choices=['O0', 'O1', 'O2', 'O3'], default='O3')
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, action='append', default=[],
                        help='Upstream kernel replacing the checkout file of the same name (negative control)')
    args = parser.parse_args(argv)
    replacements = {s.name: s.resolve() for s in args.source}
    if (len(replacements) != len(args.source) or set(replacements) - set(KERNELS)
            or not all(s.is_file() for s in replacements.values())):
        parser.error(f'--source must name existing files among {sorted(KERNELS)}, each once')
    replaced = {KERNELS[k] for k in replacements}
    here = Path(__file__).resolve().parent
    device = args.cortex_dfp.resolve() / 'Device/ARMCM55'
    cases_header = header()
    env = os.environ.copy()
    if args.fvp_root:
        root = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(root / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        fvp = root / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        fvp = args.fvp.resolve()
    linker_script = args.platform_linker.resolve()
    failed = False
    for image, cpu, unroll in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / 'fir_sparse_cases.h').write_text(cases_header)
        target = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', '-DARMCM55',
                  *(f'-I{d.resolve()}' for d in (args.cmsis_core / 'Include', device / 'Include'))]
        cflags = [*target, f'-{args.opt}', '-ffast-math', '-flax-vector-conversions', '-ffunction-sections',
                  '-fdata-sections', f'-DSPARSE_IMAGE="{image}"', f'-I{build}', f'-I{REPO / "Include"}',
                  f'-I{REPO / "PrivateInclude"}']
        if unroll:
            cflags.append('-DARM_MATH_LOOPUNROLL')
        if 'clang' in Path(args.compiler).name:
            cflags.insert(0, '--target=arm-none-eabihf')
        fi = REPO / 'Source/FilteringFunctions'
        sources = [replacements.get(k, fi / k) for k in KERNELS]
        sources += [fi / f'arm_fir_sparse_init_{t}.c' for t in TYPES]
        sources += [here / 'fir_sparse_short_taps.c', here / 'corstone300_console.c']
        objects = []
        for source in sources:
            objects.append(str(build / (source.stem + '.o')))
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', objects[-1]], check=True)
        elf = build / 'fir_sparse_short_taps.elf'
        subprocess.run([args.linker, *target, *objects, str(device / 'Source/startup_ARMCM55.c'),
                        str(device / 'Source/system_ARMCM55.c'), f'-L{linker_script.parent}', f'-T{linker_script}',
                        '--specs=nosys.specs', '-Wl,--gc-sections', '-lm', '-o', str(elf)], check=True)
        cmd = [str(fvp), '-a', str(elf)]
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
        ok = verdict(image, log, result.returncode, replaced)
        if replaced:
            print(f'negative control ({image}) ' + ('failed as expected' if ok else 'did not fail as expected'))
        failed |= not ok
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
