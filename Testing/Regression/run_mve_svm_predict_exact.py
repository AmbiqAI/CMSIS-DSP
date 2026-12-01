#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build/run the SVM prediction regression (arm_svm_linear_predict, arm_svm_polynomial_predict,
arm_svm_rbf_predict and arm_svm_sigmoid_predict, float32 and float16) on Corstone-300 (M55).

A case is one prediction: a kernel, a number of support vectors from 0 to 17, a vector dimension that covers
every remainder of the Helium column loops, the dual coefficients and an intercept. The dual coefficients, the
support vectors and the input vector each end at an MPU guard (see mve_svm_predict_exact.c). The class is compared
with the one this file computes in integers, and the inputs are chosen so that it does not depend on the order of
the sums or on the accuracy of exp and tanh:

  linear, polynomial  small integers, so every product, power and sum is exact in float16 too. Three intercepts
                      put the decision value at 1, 0 and -1: a sum that is off by any integer changes a class.
  rbf                 a support vector is the input (the kernel is 1) or differs from it by 4 in one element
                      (exp(-16) or less); the dual coefficients are 1 or -1 and the intercepts put the decision
                      value at 1/2 and -1/2.
  sigmoid             the argument of tanh is -16, 0 or 16 (the kernel is -1, 0 or 1), with the same dual
                      coefficients and intercepts as rbf.

In the rbf and sigmoid cases a kernel value within 1/64 of the ideal one keeps the class (see MARGIN). Next to
these dense cases, a one-coefficient case gives a single support vector a coefficient, at each position in turn
and with either sign, and an intercept the coefficient must overcome: the class is wrong when that vector's
kernel value is weighted with any other coefficient.

The regression compiles with the given compiler (Arm GNU or ATfE clang) and links with an Arm GNU toolchain. Two
images are built and run, Helium (-mcpu=cortex-m55) and scalar (-mcpu=cortex-m55+nomve); each must pass. Built
with Arm GNU, the scalar image leaves the float16 kernels out (see image_types).

For the negative control, pass unmodified upstream kernels through --source: each replaces the checkout's file of
the same name. The Helium image must then report exactly the cases upstream_reads_past and upstream_class give for
what was replaced (control_verdict), and the scalar image must still pass.
"""
import argparse
import collections
import functools
import os
import re
import subprocess
from pathlib import Path

SV = 'Source/SVMFunctions/'
KINDS = ('linear', 'polynomial', 'rbf', 'sigmoid')
TYPES = ('f32', 'f16')
# The kernels whose decision value is an exact integer; the others' is an integer and a half.
EXACT = ('linear', 'polynomial')
KERNELS = [SV + f'arm_svm_{k}_predict_{t}.c' for t in TYPES for k in KINDS]
SUPPORT = [SV + f'arm_svm_{k}_init_{t}.c' for t in TYPES for k in KINDS] + [
    'Source/CommonTables/arm_common_tables.c', 'Source/CommonTables/arm_common_tables_f16.c']
BUILDS = (('helium', 'cortex-m55'), ('scalar', 'cortex-m55+nomve'))
LANES = {'f32': 4, 'f16': 8}
COUNTS = tuple(range(18))
# Every remainder of four and of eight columns after no, one and two whole vectors.
DIMS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17)
# The dimensions of the one-coefficient cases.
HOT_DIMS = (3, 8, 17)
# classes[0] is the class of a decision value that is not above zero.
CLASSES = (11, 22)
# The exact integers of float16 end at 2^11; no partial sum of a linear or polynomial case reaches it.
EXACT_LIMIT = 2**11
# Twice the distance of an rbf or sigmoid decision value from zero that the dual coefficients' rounding and the
# kernels' error may use up: with 17 coefficients of magnitude 1, sums below 32 (float16 rounds them by at most
# 1/128 each) and kernel values within 1/64, the decision value moves by less than 17/64 + 20/128 < 1/2.
MARGIN = 1
SET_FIELDS = 'kind count dim hot gamma coef0 degree x dual sv k'
Set = collections.namedtuple('Set', SET_FIELDS)
# intercept2 is twice the intercept. hot is the support vector that alone has a coefficient, coef, or -1 for
# the dual coefficients of the set.
Case = collections.namedtuple('Case', 'kind count dim intercept2 hot coef')


class Generator:
    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF or 1

    def word(self):
        s = self.state
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        self.state = s
        return s

    def pick(self, values):
        return values[(self.word() >> 8) % len(values)]


def sign(value):
    return (value > 0) - (value < 0)


@functools.lru_cache(maxsize=None)
def input_set(kind, count, dim, hot=False):
    """The inputs of a kernel at a shape, as integers: the parameters, the input vector x, the dual coefficients
    of the dense cases, the support vectors row by row, and k, the ideal kernel value of each support vector.

    The dot product of a support vector and x is set through the vector's first element (x[0] is 1 or -1); the
    other elements are -1, 0 or 1. A hot set, for the one-coefficient cases, has no kernel value of zero."""
    rng = Generator(0x9E3779B9 ^ (KINDS.index(kind) << 24 | count << 16 | dim << 8 | int(hot)))
    x = [rng.pick((-1, 1))] + [rng.pick((-1, 0, 1)) for _ in range(dim - 1)]
    gamma = coef0 = degree = 0
    if kind == 'polynomial':
        degree = rng.pick((1, 2, 3))
        gamma = rng.pick((1, 2))
        coef0 = rng.pick((-2, 0, 2)) if gamma == 1 else rng.pick((-1, 1))
    elif kind == 'rbf':
        gamma = rng.pick((1, 2))
    elif kind == 'sigmoid':
        gamma = rng.pick((1, 2))
        coef0 = rng.pick((-16, 0, 16))
    dual, sv, k = [], [], []
    for _ in range(count):
        if kind == 'rbf':
            row = list(x)
            near = hot or rng.pick((True, False))
            if not near:
                row[(rng.word() >> 8) % dim] += rng.pick((-4, 4))
            value = int(near)
        else:
            if kind == 'linear':
                dot = value = rng.pick((-3, -2, -1, 1, 2, 3))
            elif kind == 'polynomial':
                argument = rng.pick((-3, -1, 1, 3))
                dot, value = (argument - coef0) // gamma, argument**degree
            else:
                argument = rng.pick((-16, 16) if hot else (-16, 0, 16))
                dot, value = (argument - coef0) // gamma, sign(argument)
            tail = [rng.pick((-1, 0, 1)) for _ in range(dim - 1)]
            row = [x[0] * (dot - sum(a * b for a, b in zip(x[1:], tail)))] + tail
        dual.append(rng.pick((-2, -1, 1, 2) if kind in EXACT else (-1, 1)))
        sv += row
        k.append(value)
    return Set(kind, count, dim, hot, gamma, coef0, degree, x, dual, sv, k)


def kernel_value(s, row):
    """The kernel of support vector `row` of a set from its definition, as an integer or, where the model
    takes exp(-16 or less) for 0 and tanh(+-16) for +-1, as that ideal value."""
    v = s.sv[row * s.dim:(row + 1) * s.dim]
    if s.kind == 'rbf':
        distance = sum((a - b)**2 for a, b in zip(s.x, v))
        if distance and s.gamma * distance < 16:
            raise ValueError('an rbf support vector is neither the input nor far from it')
        return int(distance == 0)
    dot = sum(a * b for a, b in zip(s.x, v))
    if s.kind == 'linear':
        return dot
    argument = s.gamma * dot + s.coef0
    if s.kind == 'polynomial':
        return argument**s.degree
    if argument not in (-16, 0, 16):
        raise ValueError('a sigmoid argument is not -16, 0 or 16')
    return sign(argument)


def cases(kinds=KINDS, counts=COUNTS, dims=DIMS, hot_dims=HOT_DIMS):
    """The cases of the given kernels. A dense case uses the dual coefficients of its set and one of the
    intercepts that put the decision value at 1, 0 and -1 (rbf, sigmoid: 1/2 and -1/2). A one-coefficient case
    puts it at 1 or -1 (1/2 or -1/2) with a coefficient whose term has that sign and twice the size."""
    out = []
    for kind in kinds:
        step = 2 if kind in EXACT else 1
        for count in counts:
            for dim in dims:
                s = input_set(kind, count, dim)
                raw2 = 2 * sum(d * k for d, k in zip(s.dual, s.k))
                targets = (2, 0, -2) if kind in EXACT else (1, -1)
                out += [Case(kind, count, dim, target - raw2, -1, 0) for target in targets]
            for dim in hot_dims if count else ():
                s = input_set(kind, count, dim, True)
                for position in range(count):
                    for side in (1, -1):
                        coef = side * step * sign(s.k[position])
                        out.append(Case(kind, count, dim, side * step - 2 * coef * s.k[position], position, coef))
    return out


def case_set(case):
    return input_set(case.kind, case.count, case.dim, case.hot >= 0)


def coefficients(case):
    """The dual coefficients of a case."""
    if case.hot < 0:
        return list(case_set(case).dual)
    return [case.coef if row == case.hot else 0 for row in range(case.count)]


def coefficient_row(kind, count, row, upstream=False):
    """The dual coefficient that weights support vector `row`. The upstream Helium arm_svm_sigmoid_predict_f32
    and _f16 leave the coefficient pointer where it was after their two-row block, so with a count that is 3
    modulo 4 the last vector takes the coefficient of the vector two before it."""
    if upstream and kind == 'sigmoid' and count % 4 == 3 and row == count - 1:
        return count - 3
    return row


def decision2(case, upstream=False):
    """Twice the decision value of a case: the intercept plus the weighted kernel values."""
    dual, s = coefficients(case), case_set(case)
    return case.intercept2 + 2 * sum(dual[coefficient_row(case.kind, case.count, row, upstream)] * s.k[row]
                                     for row in range(case.count))


def expected(case, upstream=False):
    """The index of the class of a case in CLASSES."""
    return int(decision2(case, upstream) > 0)


def magnitude(case):
    """Bounds on the partial sums of a case in any order of summation: (of a dot product or squared distance,
    of the intercept and the weighted kernel values across the support vectors). A sum that holds the intercept
    is the decision value less the terms it still lacks. The linear kernels weight and add the products of
    several support vectors lane by lane, so their terms are the weighted products."""
    s, dual = case_set(case), coefficients(case)
    rows = [s.sv[row * s.dim:(row + 1) * s.dim] for row in range(s.count)]
    if s.kind == 'rbf':
        dots = [sum((a - b)**2 for a, b in zip(s.x, row)) for row in rows]
    else:
        dots = [sum(abs(a * b) for a, b in zip(s.x, row)) for row in rows]
    if s.kind == 'linear':
        terms = sum(abs(d) * dot for d, dot in zip(dual, dots))
    else:
        terms = sum(abs(d * k) for d, k in zip(dual, s.k))
    return max(dots, default=0), terms + (abs(decision2(case)) + 1) // 2


def upstream_reads_past(kind, kind_type, count):
    """Whether the upstream Helium kernel reads past its dual coefficients. The polynomial, rbf and sigmoid
    kernels load a whole vector of them for a block of four, two or one support vectors and mask the sum: the
    float32 kernels where the count is not a multiple of four, the float16 kernels, whose vector holds eight,
    at every count. The linear kernels load them one at a time. No kernel reads past its support vectors or its
    input, whose last partial vector is loaded under a predicate."""
    if kind == 'linear' or count == 0:
        return False
    return kind_type == 'f16' or count % LANES['f32'] != 0


def set_key(case):
    return (case.kind, case.count, case.dim, case.hot >= 0)


def header(case_list):
    """The generated header: the sets (parameters, input, dual coefficients and support vectors as int8_t) and
    the cases with their expected class index."""
    offsets, pool, sets, rows = {}, [], [], []
    for case in case_list:
        key = set_key(case)
        if key not in offsets:
            s = case_set(case)
            offsets[key] = len(sets)
            sets.append(f'    {{{len(pool)}, {KINDS.index(s.kind)}, {s.count}, {s.dim}}},')
            pool += [s.gamma, s.coef0, s.degree] + s.x + s.dual + s.sv
        rows.append(f'    {{{offsets[key]}, {case.intercept2}, {case.hot}, {case.coef}, {expected(case)}}},')
    if any(not -128 <= v <= 127 for v in pool):
        raise ValueError('an input does not fit int8_t')
    values = [', '.join(str(v) for v in pool[n:n + 24]) for n in range(0, len(pool), 24)]
    return (f'#define SVM_MAX_COUNT {max(c.count for c in case_list)}u\n'
            f'#define SVM_MAX_DIM {max(c.dim for c in case_list)}u\n'
            f'#define SVM_CLASS_0 {CLASSES[0]}\n#define SVM_CLASS_1 {CLASSES[1]}\n'
            f'#define SVM_SET_COUNT {len(sets)}u\n#define SVM_CASE_COUNT {len(rows)}u\n'
            f'static const svm_set_t SVM_SETS[{len(sets)}] = {{\n' + '\n'.join(sets) + '\n};\n'
            f'static const svm_case_t SVM_CASES[{len(rows)}] = {{\n' + '\n'.join(rows) + '\n};\n'
            f'static const int8_t SVM_POOL[{len(pool)}] = {{\n    ' + ',\n    '.join(values) + '\n};\n')


def image_types(image, is_clang):
    """The types an image runs. For a CPU with FP16 but without MVE, Arm GNU 14.3.1 loads and stores __fp16 with
    vld1.16/vst1.16, Advanced SIMD instructions the Cortex-M55 does not have, so its scalar image faults in any
    float16 code; ATfE uses vldr.16/vstr.16."""
    return TYPES if image == 'helium' or is_clang else ('f32',)


def pass_line(case_list, types, image):
    return f'PASS: {len(case_list) * len(types)} SVM prediction cases ({image})'


def passed(log, returncode, case_list, types, image):
    lines = [line.strip() for line in log.splitlines()]
    return returncode == 0 and 'FAIL:' not in log and pass_line(case_list, types, image) in lines


FIRST_CASE = re.compile(r'FAIL: arm_svm_\w+ \d+ vectors of \d+, (dense|coefficient \d+ alone), intercept -?\d+/2: '
                        r'(reads past \w+, address 0x[0-9a-f]+, pc 0x[0-9a-f]+|class -?\d+, expected -?\d+)')


def control_verdict(log, case_list, types, replaced):
    """Why a Helium image's log is not that of the upstream kernels in replaced ((kind, type) pairs), or None
    when it is."""
    lines = [line.strip() for line in log.splitlines()]
    if any(line.startswith('PASS:') for line in lines):
        return 'the image reported PASS'
    expected_lines = set()
    for kind, kind_type in replaced:
        mine = [c for c in case_list if c.kind == kind]
        if kind_type not in types or not mine:
            continue
        name = f'arm_svm_{kind}_predict_{kind_type}'
        past = len([c for c in mine if upstream_reads_past(kind, kind_type, c.count)])
        wrong = len([c for c in mine if expected(c, True) != expected(c)])
        if past:
            expected_lines.add(f'FAIL: {name} {past} of {len(mine)} cases read past pDualCoef')
        if wrong:
            expected_lines.add(f'FAIL: {name} {wrong} of {len(mine)} cases give a wrong class')
    if not expected_lines:
        return 'nothing that was replaced reads past its dual coefficients or gives a wrong class'
    summaries = {line for line in lines if line.startswith('FAIL:') and not FIRST_CASE.fullmatch(line)}
    if summaries != expected_lines:
        return f'FAIL summaries are {sorted(summaries)}, expected {sorted(expected_lines)}'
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
                        help='Upstream arm_svm_<kernel>_predict_<type>.c replacing the checkout file of the same '
                             'name (negative control)')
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
    replaced = tuple((k, t) for t in TYPES for k in KINDS if f'arm_svm_{k}_predict_{t}.c' in replacements)
    sources = [replacements.get(Path(s).name, repo / s) for s in KERNELS] + [repo / s for s in SUPPORT]
    sources += [here / 'mve_svm_predict_exact.c', here / 'corstone300_console.c']
    is_clang = 'clang' in Path(args.compiler).name
    env = os.environ.copy()
    if args.fvp_root:
        fvp = args.fvp_root.resolve()
        env['LD_LIBRARY_PATH'] = ':'.join([str(fvp / x) for x in
            ['python/lib', 'fmtplib', 'models/Linux64_GCC-9.3']] + [env.get('LD_LIBRARY_PATH', '')])
        model_exe = fvp / 'models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55'
    else:
        model_exe = args.fvp.resolve()
    case_list = cases()
    failed = False
    for image, cpu in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        types = image_types(image, is_clang)
        (build / 'svm_predict_exact_cases.h').write_text(header(case_list))
        cflags = [f'-mcpu={cpu}', '-mthumb', '-mfloat-abi=hard', f'-{args.opt}', '-ffast-math',
                  '-flax-vector-conversions', '-ffunction-sections', '-fdata-sections', '-DARMCM55',
                  f'-DSVM_IMAGE="{image}"', f'-DSVM_EXPECT_HELIUM={int(image == "helium")}',
                  f'-DSVM_EXPECT_F16={int("f16" in types)}']
        if 'f16' not in types:
            cflags += ['-DDISABLEFLOAT16']
        if is_clang:
            cflags = ['--target=arm-none-eabihf'] + cflags
        for directory in [build, repo / 'Include', repo / 'PrivateInclude', args.cmsis_core / 'Include',
                          device / 'Include']:
            cflags += ['-I' + str(directory.resolve())]
        objects = []
        for source in sources:
            if source.stem.endswith('_f16') and 'f16' not in types:
                continue
            obj = build / (source.stem + '.o')
            subprocess.run([args.compiler, *cflags, '-c', str(source), '-o', str(obj)], check=True)
            objects.append(str(obj))
        elf = build / 'mve_svm_predict_exact.elf'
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
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        log = result.stdout + result.stderr
        (build / 'run.log').write_text(log)
        print(log, flush=True)
        # The UART shutdown path returns zero even when the test reports failure. The upstream plain C paths
        # index the dual coefficients by the support vector, so a control's scalar image passes.
        if image == 'helium' and replaced:
            verdict = control_verdict(log, case_list, types, replaced)
            if verdict:
                print(f'negative control did not fail as expected ({image}): {verdict}')
                raise SystemExit(1)
            print(f'negative control failed as expected ({image}) for ' + ', '.join(sorted(replacements)))
        elif not passed(log, result.returncode, case_list, types, image):
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
