# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Patterns for the SVMExactF32 and SVMExactF16 suites: the linear, polynomial, rbf and sigmoid SVM predictions
at each number of support vectors from 0 to 9, on inputs whose class does not depend on the order of the sums or
on the accuracy of exp and tanh.

Run from anywhere: python Testing/PatternGeneration/SVMExact.py

The cases and their classes come from the model of Regression/run_mve_svm_predict_exact.py, which is imported,
not copied, and which runs the same kernels on Corstone-300 against MPU guards: small integers for the linear and
polynomial kernels, support vectors that are the input or far from it for rbf, and arguments of -16, 0 and 16 for
the tanh of sigmoid. The counts reach the four-row, two-row and one-row blocks of the Helium kernels; the
dimensions leave 3, 0 and 1 columns after the float32 kernels' vectors of four and 3, 0 and 1 after the float16
kernels' vectors of eight.

Each kernel has three files per suite. A configuration row is a call: (support vectors, dimension, offset of its
inputs, twice the intercept, the support vector that alone has a coefficient or -1, that coefficient, gamma,
coef0, degree). The inputs of a call are its input vector, the dual coefficients of the dense calls and the
support vectors, row by row. The integers are the same in both suites.
"""
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Regression'))
import run_mve_svm_predict_exact as model  # noqa: E402

FOLDERS = {t: os.path.join(HERE, '..', 'Patterns', 'DSP', 'SVM', 'SVMExact' + t.upper()) for t in model.TYPES}
NAMES = {'linear': 'Linear', 'polynomial': 'Poly', 'rbf': 'RBF', 'sigmoid': 'Sigmoid'}
COUNTS = tuple(range(10))
DIMS = (3, 8, 17)
# The dimension of the one-coefficient calls.
HOT_DIMS = (3,)
ROW = ('support vectors', 'dimension', 'offset of the inputs', 'twice the intercept', 'lone coefficient at',
       'lone coefficient', 'gamma', 'coef0', 'degree')
# kind: (width letter of the pattern file, hex digits, struct format of a float)
FORMATS = {'f32': ('W', 8, '<f'), 'f16': ('H', 4, '<e'), 's16': ('H', 4, None), 's32': ('W', 8, None)}


def calls(kind):
    """The cases of a kernel, in the order of its configuration rows."""
    return model.cases((kind,), COUNTS, DIMS, HOT_DIMS)


def tables(kind):
    """(configuration values, input pool, classes) of a kernel's calls, as integers."""
    configs, pool, refs, offsets = [], [], [], {}
    for case in calls(kind):
        key, s = model.set_key(case), model.case_set(case)
        if key not in offsets:
            offsets[key] = len(pool)
            pool += s.x + s.dual + s.sv
        configs += [case.count, case.dim, offsets[key], case.intercept2, case.hot, case.coef, s.gamma, s.coef0,
                    s.degree]
        refs.append(model.CLASSES[model.expected(case)])
    return configs, pool, refs


def render(kind, values, comments):
    letter, digits, real = FORMATS[kind]
    lines = [letter, str(len(values))]
    for value, comment in zip(values, comments):
        if real:
            bits = int.from_bytes(struct.pack(real, value), 'little')
        else:
            bits = value & (16**digits - 1)
        lines += [f'// {comment}', f'0x{bits:0{digits}X}']
    return '\n'.join(lines) + '\n'


def patterns(kind_type):
    """{file name: contents} of a suite's pattern folder."""
    files = {}
    for kind in model.KINDS:
        configs, pool, refs = tables(kind)
        files[f'Inputs{NAMES[kind]}1_{kind_type}.txt'] = render(kind_type, pool, [str(v) for v in pool])
        files[f'Configs{NAMES[kind]}1_s16.txt'] = render('s16', configs,
                                                         [ROW[n % len(ROW)] for n in range(len(configs))])
        files[f'Refs{NAMES[kind]}1_s32.txt'] = render('s32', refs, [str(v) for v in refs])
    return files


def generatePatterns():
    for kind_type, folder in FOLDERS.items():
        os.makedirs(folder, exist_ok=True)
        for name, text in patterns(kind_type).items():
            with open(os.path.join(folder, name), 'w') as out:
                out.write(text)


if __name__ == '__main__':
    generatePatterns()
