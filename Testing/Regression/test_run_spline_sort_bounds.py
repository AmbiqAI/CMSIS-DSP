#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model and the case plan of run_spline_sort_bounds.py, and for the SortExactF32 patterns made
from them: python3 -m unittest Testing/Regression/test_run_spline_sort_bounds.py"""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import re
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'PatternGeneration'))
import fvp_ci_plan  # noqa: E402
import run_spline_sort_bounds as ssb  # noqa: E402
import SortExactF32 as suite  # noqa: E402

POOL = ssb.sort_pool()
SORTS = ssb.sort_cases(POOL)
INSTANCES = ssb.spline_instances()
SPLINES = ssb.spline_cases()
F = Fraction


def as_f32(value):
    return struct.unpack('<f', struct.pack('<I', ssb.f32_bits(value)))[0]


def upstream_bitonic(values, direction):
    """What upstream's plain C arm_bitonic_sort_f32 gives: a length that is not a power of two is copied, and the
    passes after the first comparison of a block always order upwards."""
    v, n, size = list(values), len(values), 2
    if n & (n - 1):
        return v

    def exchange(i, j, wanted):
        if wanted == (v[i] > v[j]):
            v[i], v[j] = v[j], v[i]

    while size <= n:
        for block in range(0, n, size):
            for k in range(size // 2):
                exchange(block + k, block + size - 1 - k, direction)
            step = size // 4
            while step:
                for i in range(block, block + size):
                    if (i - block) // step % 2 == 0:
                        exchange(i, i + step, ssb.ASCENDING)
                step //= 2
        size *= 2
    return v


def network(n, direction):
    """The comparators (i, j) of the bitonic sorting network of the next power of two from n, without those that
    reach past n."""
    def merge(lo, size):
        if size < 2:
            return []
        half = size // 2
        return [(lo + k, lo + k + half) for k in range(half)] + merge(lo, half) + merge(lo + half, half)

    def sort(lo, size):
        if size < 2:
            return []
        half = size // 2
        return (sort(lo, half) + sort(lo + half, half) + [(lo + k, lo + size - 1 - k) for k in range(half)]
                + merge(lo, half) + merge(lo + half, half))

    size = 1
    while size < n:
        size *= 2
    return [(i, j) for i, j in sort(0, size) if j < n]


class Float32(unittest.TestCase):
    def test_bits(self):
        self.assertEqual(ssb.f32_bits(0), 0)
        self.assertEqual(ssb.f32_bits(1), 0x3F800000)
        self.assertEqual(ssb.f32_bits(F(-37, 16)), 0xC0140000)
        self.assertEqual(ssb.f32_bits(2**24 + 2), 0x4B800001)

    def test_rejects_what_a_float32_cannot_hold(self):
        for value in (F(1, 3), 2**24 + 1, F(1, 2**150)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ssb.f32_bits(value)
        with self.assertRaises(OverflowError):
            ssb.f32_bits(2**200)


class SortPlan(unittest.TestCase):
    def test_pool_is_exact_with_ties_and_no_special_value(self):
        self.assertEqual(len(POOL), 4 * ssb.SEGMENT)
        bits = [ssb.f32_bits(v) for v in POOL]
        self.assertTrue(all(b & 0x7F800000 != 0x7F800000 for b in bits))  # no infinity, no NaN
        self.assertNotIn(0x80000000, bits)                              # one kind of zero
        self.assertIn(0, bits)
        ascending, descending = POOL[ssb.SEGMENT:2 * ssb.SEGMENT], POOL[2 * ssb.SEGMENT:3 * ssb.SEGMENT]
        self.assertEqual(ascending, sorted(set(ascending)))
        self.assertEqual(descending, sorted(set(descending), reverse=True))
        self.assertEqual(set(POOL[3 * ssb.SEGMENT:]), {F(-3, 2), F(0), F(9, 4)})

    def test_every_algorithm_runs_every_size_direction_and_placement(self):
        self.assertEqual(len(SORTS), 532)
        self.assertEqual(ssb.SORT_SIZES[:6], (0, 1, 2, 3, 4, 5))
        # Every power of two that a block of the image and a buffer of the suite hold, and the sizes around them.
        self.assertEqual([n for n in ssb.SORT_SIZES if n & (n - 1) == 0], [0, 1, 2, 4, 8, 16, 32, 64])
        self.assertTrue({3, 5, 7, 9, 15, 17, 31, 33, 63} < set(ssb.SORT_SIZES))
        self.assertEqual(ssb.SORT_NAMES, ('bitonic', 'bubble', 'heap', 'insertion', 'quick', 'selection', 'merge'))
        seen = Counter((alg, n, direction, inplace) for alg, direction, inplace, n, *_ in SORTS)
        self.assertEqual(set(seen.values()), {1})
        self.assertEqual(set(seen), {(alg, n, direction, inplace) for alg in range(7) for n in ssb.SORT_SIZES
                                     for direction in (0, 1) for inplace in (0, 1)})

    def test_algorithms_share_their_inputs(self):
        per_alg = [[(d, i, n, xo, e) for alg, d, i, n, xo, e in SORTS if alg == k] for k in range(7)]
        self.assertTrue(all(rows == per_alg[0] for rows in per_alg))

    def test_each_direction_and_placement_meets_each_kind_of_input(self):
        seen = Counter((direction, inplace, xo // ssb.SEGMENT) for alg, direction, inplace, n, xo, _ in SORTS
                       if alg == ssb.BITONIC and n >= 4)
        self.assertEqual(set(seen), {(d, i, segment) for d in (0, 1) for i in (0, 1) for segment in range(4)})
        self.assertGreaterEqual(min(seen.values()), 3)

    def test_rows_stay_in_their_segment_and_in_the_image_types(self):
        for alg, direction, inplace, n, xo, expected in SORTS:
            self.assertLessEqual(xo % ssb.SEGMENT + n, ssb.SEGMENT)
            self.assertLess(xo, 2**16)
            self.assertLess(n, 2**8)
            self.assertLessEqual(4 * n, 256)  # BLOCK_BYTES of spline_sort_bounds.c
            self.assertEqual(len(expected), n)

    def test_expected_is_the_sorted_input(self):
        for alg, direction, inplace, n, xo, expected in SORTS:
            values = POOL[xo:xo + n]
            self.assertEqual(expected, sorted(values, reverse=direction == ssb.DESCENDING))
            self.assertEqual(Counter(expected), Counter(values))

    def test_the_truncated_network_sorts(self):
        # The network the kernel runs for n elements: by the 0-1 principle it sorts if it sorts every 0/1 input.
        for n in range(13):
            comparators = network(n, ssb.ASCENDING)
            for word in range(2**n):
                for direction in (ssb.ASCENDING, ssb.DESCENDING):
                    v = [word >> i & 1 for i in range(n)]
                    for i, j in comparators:
                        if direction == (v[i] > v[j]):
                            v[i], v[j] = v[j], v[i]
                    self.assertEqual(v, sorted(v, reverse=direction == ssb.DESCENDING), (n, word, direction))
        for row in SORTS[:len(SORTS) // 7]:
            alg, direction, inplace, n, xo, expected = row
            v = POOL[xo:xo + n]
            for i, j in network(n, direction):
                if direction == (v[i] > v[j]):
                    v[i], v[j] = v[j], v[i]
            self.assertEqual(v, expected, row[:5])

    def test_rows_that_upstream_bitonic_sort_fails(self):
        self.assertEqual(upstream_bitonic([3, 1, 2], ssb.ASCENDING), [3, 1, 2])
        self.assertEqual(upstream_bitonic([4, 2, 3, 1], ssb.ASCENDING), [1, 2, 3, 4])
        self.assertEqual(upstream_bitonic([2, 1], ssb.DESCENDING), [2, 1])
        self.assertEqual(upstream_bitonic([1, 2, 3, 4], ssb.DESCENDING), [3, 4, 1, 2])
        first, failed = {}, 0
        for alg, direction, inplace, n, xo, expected in SORTS:
            if alg == ssb.BITONIC and upstream_bitonic(POOL[xo:xo + n], direction) != expected:
                failed += 1
                first.setdefault(n, direction)
        # Ascending fails first at each length that is not a power of two, descending at each power of two from
        # 4: the two lines the negative control asks for come from blockSize 3 and 4.
        self.assertEqual(first, {n: int(n & (n - 1) != 0) for n in ssb.SORT_SIZES if n > 2})
        self.assertEqual(failed, 41)
        # The two lines of Control below.
        for line, n in ((Control.UNSORTED, 3), (Control.ASCENDING, 4)):
            alg, direction, inplace, n, xo, expected = next(
                row for row in SORTS if row[3] == n and upstream_bitonic(POOL[row[4]:row[4] + n], row[1]) != row[5])
            got = upstream_bitonic(POOL[xo:xo + n], direction)
            self.assertEqual((alg, inplace, got[0] != expected[0]), (ssb.BITONIC, 0, True))
            self.assertEqual(line, f'FAIL: arm_bitonic_sort_f32 blockSize={n} dir={direction} out-of-place '
                                   f'end-guarded: output 0 got 0x{ssb.f32_bits(got[0]):08x} expected '
                                   f'0x{ssb.f32_bits(expected[0]):08x}')
        self.assertTrue(all(upstream_bitonic(POOL[xo:xo + n], direction) != expected
                            for alg, direction, inplace, n, xo, expected in SORTS
                            if alg == ssb.BITONIC and direction == ssb.DESCENDING and n in (4, 8, 16, 32, 64)))

    def test_large_bitonic_input_is_a_permutation(self):
        self.assertEqual(ssb.BITONIC_LARGE, ((32768, 1), (65536, 1), (65536, 0), (1000, 1), (40000, 0)))
        for n, direction in ssb.BITONIC_LARGE:
            values = ssb.bitonic_large_input(n)
            self.assertEqual(sorted(values), list(range(n)))
            self.assertNotEqual(values, sorted(values))
            self.assertNotEqual(values, sorted(values, reverse=True))
            self.assertLessEqual(n, 65536)  # LARGE_MAX of spline_sort_bounds.c and of the suite
        with self.assertRaises(ValueError):
            ssb.bitonic_large_input(3 * ssb.BITONIC_MULTIPLIER)  # shares a factor with the multiplier
        with self.assertRaises(ValueError):
            ssb.bitonic_large_input(2**17)                       # i * multiplier would not fit in 32 bits


class SplineModel(unittest.TestCase):
    X = [F(0), F(1), F(3)]
    Y = [F(1, 16), F(3, 16), F(5, 16)]
    B, C, D = [F(1), F(-2)], [F(2), F(0)], [F(-1), F(3)]

    def poly(self, i, q):
        t = q - self.X[i]
        return self.Y[i] + self.B[i] * t + self.C[i] * t * t + self.D[i] * t * t * t

    def evaluate(self, queries):
        return ssb.spline_eval(self.X, self.Y, self.B, self.C, self.D, queries)

    def test_interval_selection(self):
        self.assertEqual(self.evaluate([]), [])
        # A query on a node takes the interval below it; the first and the last interval extrapolate.
        queries = [F(-1), F(0), F(1, 2), F(1), F(3, 2), F(3), F(4)]
        self.assertEqual(self.evaluate(queries), [self.poly(i, q) for i, q in zip((0, 0, 0, 0, 1, 1, 1), queries)])

    def test_scan_is_forward_only(self):
        # After a query in the second interval, a smaller one keeps that interval, as in the kernel.
        self.assertEqual(self.evaluate([F(2), F(1, 2)]), [self.poly(1, F(2)), self.poly(1, F(1, 2))])

    def test_matches_float_evaluation(self):
        queries = [F(k, 2) for k in range(-2, 9)]
        index = [0 if q <= 1 else 1 for q in queries]
        for got, i, q in zip(self.evaluate(queries), index, queries):
            t = float(q - self.X[i])
            expected = float(self.Y[i]) + float(self.B[i]) * t + float(self.C[i]) * t * t + float(self.D[i]) * t * t * t
            self.assertEqual(as_f32(got), expected)

    def test_rejects_inexact_and_zero_results(self):
        with self.assertRaises(ValueError):
            ssb.spline_eval(self.X, self.Y, [F(1, 3), F(1)], self.C, self.D, [F(1, 2)])
        with self.assertRaises(ValueError):
            ssb.spline_eval(self.X, [F(2**24), F(0), F(0)], [F(1), F(1)], self.C, self.D, [F(1, 2)])
        with self.assertRaises(ValueError):
            ssb.spline_eval(self.X, [F(0)] * 3, [F(0)] * 2, [F(0)] * 2, [F(0)] * 2, [F(1, 2)])


class SplinePlan(unittest.TestCase):
    def test_instances(self):
        self.assertEqual([(ssb.SPLINE_KINDS[kind], len(x)) for kind, x, *_ in INSTANCES],
                         [('direct', 2), ('natural', 2), ('direct', 3), ('natural', 3), ('parabolic', 3),
                          ('direct', 5), ('natural', 5), ('parabolic', 5)])
        for kind, x, y, b, c, d in INSTANCES:
            n = len(x)
            self.assertEqual((len(y), len(b), len(c), len(d)), (n, n - 1, n - 1, n - 1))
            self.assertTrue(all(hi - lo in (F(1, 2), 1, 2) for lo, hi in zip(x, x[1:])))
            self.assertTrue(all((v * 16).denominator == 1 and (v * 16).numerator % 2 == 1 for v in y))
            if kind == ssb.DIRECT:
                self.assertTrue(any(c) and any(d))
            else:
                slope = ssb.SLOPES[kind]
                self.assertTrue(all((y1 - y0) == slope * (x1 - x0) for x0, x1, y0, y1 in zip(x, x[1:], y, y[1:])))
                self.assertEqual((b, c, d), ([slope] * (n - 1), [0] * (n - 1), [0] * (n - 1)))

    def test_queries(self):
        x = [F(v) for v in ssb.SPLINE_NODES[5]]
        for layout in ssb.SPLINE_LAYOUTS:
            for n in ssb.SPLINE_SIZES:
                queries = ssb.spline_queries(x, layout, n)
                self.assertEqual(len(queries), n)
                self.assertEqual(queries, sorted(queries))
                self.assertTrue(all((2 * q).denominator == 1 for q in queries))
        self.assertEqual(ssb.spline_queries(x, 'inside', 9)[0], x[0])
        self.assertEqual(ssb.spline_queries(x, 'inside', 9)[-1], x[-1])
        self.assertTrue(all(x[0] <= q <= x[1] for q in ssb.spline_queries(x, 'first', 9)))
        self.assertEqual(set(ssb.spline_queries(x, 'node', 9)), {x[-1]})
        self.assertTrue(all(q < x[0] for q in ssb.spline_queries(x, 'below', 9)))
        self.assertTrue(all(q > x[-1] for q in ssb.spline_queries(x, 'above', 9)))
        span = ssb.spline_queries(x, 'span', 9)
        self.assertTrue(span[0] < x[0] and span[-1] > x[-1])

    def test_cases(self):
        self.assertEqual(len(SPLINES), 392)
        self.assertEqual(ssb.SPLINE_SIZES[:6], (0, 1, 2, 3, 4, 5))
        sizes = Counter((index, len(queries)) for index, _, queries, _ in SPLINES)
        for index in range(len(INSTANCES)):
            self.assertEqual(sizes[(index, 0)], 1)
            self.assertTrue(all(sizes[(index, n)] == len(ssb.SPLINE_LAYOUTS) for n in ssb.SPLINE_SIZES[1:]))
        for index, layout, queries, expected in SPLINES:
            self.assertEqual(len(expected), len(queries))
            self.assertLess(len(queries), 2**8)
            self.assertNotIn(0, expected)
            for value in expected:
                ssb.f32_bits(value)
        # Collinear instances give the line itself, inside and outside the nodes.
        for index, layout, queries, expected in SPLINES:
            kind, x, y, *_ = INSTANCES[index]
            if kind != ssb.DIRECT:
                slope = ssb.SLOPES[kind]
                self.assertEqual(expected, [y[0] + slope * (q - x[0]) for q in queries])

    def test_cases_end_inside_the_nodes_and_beyond_them(self):
        # The upstream kernel read xq[blockSize] whenever the last query was not beyond the last node.
        last_inside = sum(1 for index, _, queries, _ in SPLINES if queries and queries[-1] <= INSTANCES[index][1][-1])
        last_beyond = sum(1 for index, _, queries, _ in SPLINES if queries and queries[-1] > INSTANCES[index][1][-1])
        self.assertEqual((last_inside, last_beyond), (264, 120))


class Header(unittest.TestCase):
    def test_tables(self):
        text = ssb.header()
        counts = {name: int(count) for name, count in re.findall(r'(SSB_\w+)\[(\d+)\]', text)}
        self.assertEqual(counts['SSB_SORTS'], len(SORTS))
        self.assertEqual(counts['SSB_INSTANCES'], len(INSTANCES))
        self.assertEqual(counts['SSB_SPLINES'], len(SPLINES))
        self.assertEqual(counts['SSB_LAYOUTS'], len(ssb.SPLINE_LAYOUTS))
        self.assertEqual(counts['SSB_BITONIC_LARGE'], 5)
        self.assertIn('SSB_BITONIC_LARGE[5] = {{32768U, 1}, {65536U, 1}, {65536U, 0}, {1000U, 1}, {40000U, 0}};', text)
        words = re.search(r'SSB_BITS\[\d+\] = \{(.*?)\};', text, re.S).group(1)
        self.assertEqual(len(re.findall(r'0x[0-9A-F]{8}U', words)), counts['SSB_BITS'])
        self.assertIn('#define SSB_BITONIC_MULTIPLIER 40503U', text)
        # Every offset a row names lies inside the table.
        rows = re.search(r'SSB_SORTS\[\d+\] = \{(.*?)\};', text, re.S).group(1)
        for row in re.findall(r'\{([^{}]*)\}', rows):
            alg, direction, inplace, n, x, e = (int(v) for v in row.split(','))
            self.assertLessEqual(max(x, e) + n, counts['SSB_BITS'])
        rows = re.search(r'SSB_SPLINES\[\d+\] = \{(.*?)\};', text, re.S).group(1)
        for row in re.findall(r'\{([^{}]*)\}', rows):
            instance, layout, n, q, e = (int(v) for v in row.split(','))
            self.assertLess(instance, len(INSTANCES))
            self.assertLessEqual(max(q, e) + n, counts['SSB_BITS'])

    def test_pass_line(self):
        self.assertEqual(ssb.pass_line('helium'), 'PASS: 784 spline and 1069 sort bounds cases (helium)')
        self.assertEqual(ssb.pass_line('scalar'), 'PASS: 784 spline and 1069 sort bounds cases (scalar)')


class Control(unittest.TestCase):
    SPLINE, BUBBLE, SELECTION, BITONIC = ssb.KERNELS
    UNSORTED = ('FAIL: arm_bitonic_sort_f32 blockSize=3 dir=1 out-of-place end-guarded: output 0 got 0x40100000 '
                'expected 0xbfc00000')
    ASCENDING = ('FAIL: arm_bitonic_sort_f32 blockSize=4 dir=0 out-of-place end-guarded: output 0 got 0x421a8000 '
                 'expected 0x42210000')
    WRAPPED = 'FAIL: arm_bitonic_sort_f32 blockSize=32768 dir=1 in-place: did not return in 64 x 2^24 SysTick cycles'
    LINES = {
        SPLINE: 'FAIL: arm_spline_f32 n=2 direct inside blockSize=0 end-guarded: access 0 bytes past the end of xq',
        BUBBLE: 'FAIL: arm_bubble_sort_f32 blockSize=0 dir=1 out-of-place end-guarded: access 0 bytes past the end '
                'of pDst',
        SELECTION: 'FAIL: arm_selection_sort_f32 blockSize=0 dir=1 out-of-place end-guarded: did not return in 1 x '
                   '2^24 SysTick cycles',
        BITONIC: '\n'.join((UNSORTED, ASCENDING, WRAPPED)),
    }

    def test_kernels_are_the_changed_files(self):
        self.assertEqual([Path(k).name for k in ssb.KERNELS],
                         ['arm_spline_interp_f32.c', 'arm_bubble_sort_f32.c', 'arm_selection_sort_f32.c',
                          'arm_bitonic_sort_f32.c'])
        repo = HERE.parents[1]
        for source in ssb.KERNELS + ssb.OTHERS:
            self.assertTrue((repo / 'Source' / source).is_file(), source)
        self.assertFalse(set(ssb.KERNELS) & set(ssb.OTHERS))

    def test_the_ci_control_replaces_every_kernel(self):
        runner = next(r for r in fvp_ci_plan.RUNNERS if r['script'] == 'run_spline_sort_bounds.py')
        self.assertEqual(runner['control'], [a for k in ssb.KERNELS for a in ('--source', '@Source/' + k)])

    def test_accepts_the_documented_failure(self):
        for kernel, line in self.LINES.items():
            self.assertIsNone(ssb.control_verdict(kernel, f'banner\r\n{line}\r\n\nEXITTHESIM\n'), kernel)

    def test_rejects_a_pass(self):
        for kernel, line in self.LINES.items():
            log = line + '\n' + ssb.pass_line('helium') + '\n'
            self.assertIn('reports PASS', ssb.control_verdict(kernel, log))

    def test_rejects_another_kernel_or_another_failure(self):
        for kernel in ssb.KERNELS:
            for other, line in self.LINES.items():
                if other != kernel:
                    self.assertIn('no line matches', ssb.control_verdict(kernel, line + '\n'))
            self.assertIn('no line matches', ssb.control_verdict(kernel, ''))
        self.assertIn('no line matches', ssb.control_verdict(
            self.SELECTION, 'FAIL: arm_selection_sort_f32 blockSize=3 dir=1 in-place end-guarded: output 0 got '
                            '0x00000000 expected 0x3F800000\n'))
        self.assertIn('no line matches', ssb.control_verdict(
            self.SPLINE, 'FAIL: arm_spline_f32 n=2 direct inside blockSize=1 end-guarded: access 4 bytes past the '
                         'end of pDst\n'))
        self.assertIn('no line matches', ssb.control_verdict(
            self.BITONIC, 'FAIL: arm_bitonic_sort_f32 blockSize=4 dir=1 in-place end-guarded: did not return in 1 '
                          'x 2^24 SysTick cycles\n'))

    def test_the_bitonic_control_needs_each_of_its_three_failures(self):
        self.assertEqual(len(ssb.CONTROL_FAILURE[self.BITONIC]), 3)
        self.assertTrue(all(len(patterns) == 1 for kernel, patterns in ssb.CONTROL_FAILURE.items()
                            if kernel != self.BITONIC))
        lines = (self.UNSORTED, self.ASCENDING, self.WRAPPED)
        for missing in range(3):
            log = '\n'.join(line for i, line in enumerate(lines) if i != missing) + '\n'
            self.assertIn('no line matches', ssb.control_verdict(self.BITONIC, log), missing)
        # Only the 16-bit pass count, as in the checkout before the order was fixed, is not upstream's failure.
        self.assertIn("blockSize=3 dir=1", ssb.control_verdict(self.BITONIC, self.WRAPPED + '\n'))
        # An ascending sort that fails at 4 elements, or a descending one that fails first at 3, is another defect.
        self.assertIn('no line matches', ssb.control_verdict(self.BITONIC, '\n'.join(
            (self.UNSORTED, self.ASCENDING.replace('dir=0', 'dir=1'), self.WRAPPED))))
        self.assertIn('no line matches', ssb.control_verdict(self.BITONIC, '\n'.join(
            (self.UNSORTED.replace('dir=1', 'dir=0'), self.ASCENDING, self.WRAPPED))))


class SuitePatterns(unittest.TestCase):
    def test_pattern_files_are_current(self):
        made = suite.patterns()
        self.assertEqual(set(made), {p.name for p in Path(suite.FOLDER).iterdir()})
        for name, text in made.items():
            self.assertEqual(Path(suite.FOLDER, name).read_text(), text, name)

    def test_shared_rows_serve_the_seven_kernels(self):
        configs, refs = suite.tables(SORTS, ssb.BITONIC)
        self.assertEqual(len(configs), 4 * 76)
        self.assertEqual(len(refs), 4 * sum(ssb.SORT_SIZES))
        self.assertTrue(all(suite.tables(SORTS, alg) == (configs, refs) for alg in range(1, 7)))
        self.assertLessEqual(max(configs[2::4]), 64)  # MAX_N of SortExactF32.cpp
        self.assertEqual(set(configs[0::4]) | set(configs[1::4]), {0, 1})

    def test_large_rows(self):
        text = suite.patterns()['BitonicLarge1_u32.txt']
        words = [int(word, 16) for word in re.findall(r'^0x[0-9A-F]{8}$', text, re.M)]
        self.assertEqual(words, [40503, 32768, 1, 65536, 1, 65536, 0, 1000, 1, 40000, 0])

    def test_pattern_text(self):
        self.assertEqual(suite.pattern([F(1), F(-3, 2)], 'f32'), 'W\n2\n// 1.0\n0x3F800000\n// -1.5\n0xBFC00000\n')
        self.assertEqual(suite.pattern([0, 65536], 'u32'), 'W\n2\n// 0\n0x00000000\n// 65536\n0x00010000\n')
        with self.assertRaises(ValueError):
            suite.pattern([-1], 'u32')
        with self.assertRaises(ValueError):
            suite.pattern([F(1, 3)], 'f32')


if __name__ == '__main__':
    unittest.main()
