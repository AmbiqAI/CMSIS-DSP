#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the model and the case plan of run_mve_float_to_q_exact.py:
python3 -m unittest Testing/Regression/test_run_mve_float_to_q_exact.py"""
import ctypes
from fractions import Fraction
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'PatternGeneration'))
import run_mve_float_to_q_exact as f2q  # noqa: E402
import SupportExactF16 as suite16  # noqa: E402
import SupportExactF32 as suite32  # noqa: E402

POOL = f2q.pool()
BELOW_HALF = 0x3EFFFFFF  # the largest float below 0.5


def bits(value):
    return f2q.f32_bits(value)


def q(kernel, value, rounding):
    return f2q.float_to_q(kernel, value if isinstance(value, int) else bits(value), rounding)


class Narrowing(unittest.TestCase):
    def test_binary32_rounding_matches_the_c_float_type(self):
        rng = random.Random(1)
        values = [rng.uniform(-4.0, 4.0) for _ in range(2000)] + [16777217.0, 0.1, 1e-46, 3.4028235677973366e38]
        for v in values:
            self.assertEqual(f2q.narrow(v, 'f'), ctypes.c_float(v).value, v)

    def test_overflow_gives_infinity(self):
        self.assertEqual(f2q.narrow(2.0 ** 128, 'f'), math.inf)
        self.assertEqual(f2q.narrow(-1e39, 'f'), -math.inf)
        # 65520 is halfway between the largest float16 and 2^16.
        self.assertEqual(f2q.narrow(65519.0, 'e'), 65504.0)
        self.assertEqual(f2q.narrow(65520.0, 'e'), math.inf)

    def test_ties_go_to_even(self):
        self.assertEqual(f2q.narrow(2.0 ** 24 + 1, 'f'), 2.0 ** 24)
        self.assertEqual(f2q.narrow(2.0 ** 24 + 3, 'f'), 2.0 ** 24 + 4)
        self.assertEqual(f2q.narrow(2049.0, 'e'), 2048.0)


class Model(unittest.TestCase):
    def test_truncates_toward_zero_without_the_rounding_macro(self):
        for kernel, scale in (('q7', 128.0), ('q15', 32768.0), ('q31', 2.0 ** 31)):
            for scaled, expected in ((25503.8, 25503), (-25503.8, -25503), (0.999, 0), (-0.999, 0), (1.5, 1),
                                     (-1.5, -1), (2.5, 2)):
                limit = 2 ** (f2q.FLOAT_KERNELS[kernel][3] - 1)
                want = min(max(expected, -limit), limit - 1)
                self.assertEqual(q(kernel, scaled / scale, False), (want, False), (kernel, scaled))

    def test_rounding_macro_adds_half_then_truncates(self):
        self.assertEqual(q('q15', -25503.8 / 32768, True), (-25504, False))
        self.assertEqual(q('q15', 25503.5 / 32768, True), (25504, False))
        self.assertEqual(q('q15', -25503.5 / 32768, True), (-25504, False))
        self.assertEqual(q('q15', 25503.4 / 32768, True), (25503, False))
        # 0 is not greater than 0, so 0.5 is subtracted and the result is still 0.
        self.assertEqual(q('q15', 0.0, True), (0, False))
        self.assertEqual(q('q15', -0.0, True), (0, False))

    def test_rounding_macro_is_not_round_to_nearest(self):
        # (0.5 - 2^-25) + 0.5 is a tie in float and rounds to 1.0: the scalar path returns 1 where VCVTA gives 0.
        for kernel, shift in (('q7', 7), ('q15', 15), ('q31', 31)):
            x = f2q.f32_from_bits(BELOW_HALF) / 2.0 ** shift
            self.assertEqual(q(kernel, x, True), (1, False))
            self.assertEqual(q(kernel, -x, True), (-1, False))
            self.assertEqual(q(kernel, x, False), (0, False))
        # An odd integer of 24 bits plus 0.5 is a tie that rounds to the even neighbour.
        odd = 2 ** 23 + 1
        self.assertEqual(q('q31', odd / 2.0 ** 31, True), (odd + 1, False))
        self.assertEqual(q('q31', -odd / 2.0 ** 31, True), (-odd - 1, False))
        self.assertEqual(q('q31', (odd + 2) / 2.0 ** 31, True), (odd + 3, False))
        self.assertEqual(q('q31', odd / 2.0 ** 31, False), (odd, False))
        # From 2^24 the sum is the product.
        self.assertEqual(q('q31', (2 ** 24 + 2) / 2.0 ** 31, True), (2 ** 24 + 2, False))

    def test_saturation(self):
        for kernel, (_, _, _, out) in f2q.FLOAT_KERNELS.items():
            hi, lo = 2 ** (out - 1) - 1, -2 ** (out - 1)
            for rounding in (False, True):
                self.assertEqual(q(kernel, 1.0, rounding), (hi, False))
                self.assertEqual(q(kernel, -1.0, rounding), (lo, False))
                self.assertEqual(q(kernel, 1.75, rounding), (hi, False))
                self.assertEqual(q(kernel, -1.75, rounding), (lo, False))
        self.assertEqual(q('q31', 0x3F7FFFFF, False), (2 ** 31 - 128, False))
        self.assertEqual(q('q7', 127.0 / 128, False), (127, False))
        self.assertEqual(q('q15', 32767.0 / 32768, True), (32767, False))

    def test_inputs_whose_c_cast_is_undefined(self):
        for kernel, (_, _, _, out) in f2q.FLOAT_KERNELS.items():
            hi, lo = 2 ** (out - 1) - 1, -2 ** (out - 1)
            for rounding in (False, True):
                self.assertEqual(q(kernel, f2q.QNAN_BITS, rounding), (0, True))
                self.assertEqual(q(kernel, 0x7F800001, rounding), (0, True))
                self.assertEqual(q(kernel, f2q.INF_BITS, rounding), (hi, True))
                self.assertEqual(q(kernel, f2q.INF_BITS | 0x80000000, rounding), (lo, True))
                # The float product overflows to infinity.
                self.assertEqual(q(kernel, 2.0 ** 127, rounding), (hi, True))
        # q7 and q15 cast to q31_t: defined below 2^31 after scaling.
        self.assertEqual(q('q15', 65536.0, False), (32767, True))
        self.assertEqual(q('q15', 0x477FFFFF, False), (32767, False))
        self.assertEqual(q('q15', -65536.0, False), (-32768, False))
        self.assertEqual(q('q15', 0xC7800001, False), (-32768, True))
        self.assertEqual(q('q7', 2.0 ** 24, False), (127, True))
        self.assertEqual(q('q7', 0x4B7FFFFF, False), (127, False))
        # q7 with ARM_MATH_ROUNDING casts to q15_t: defined below 2^15 after scaling and the added half.
        self.assertEqual(q('q7', 256.0, True), (127, True))
        self.assertEqual(q('q7', 256.0, False), (127, False))
        self.assertEqual(q('q7', 255.99, True), (127, False))
        self.assertEqual(q('q7', -256.0, True), (-128, False))
        self.assertEqual(q('q7', -256.01, True), (-128, True))
        # q31 casts to q63_t: defined below 2^63 after scaling.
        self.assertEqual(q('q31', 2.0 ** 32, False), (2 ** 31 - 1, True))
        self.assertEqual(q('q31', 0x4F7FFFFF, False), (2 ** 31 - 1, False))
        self.assertEqual(q('q31', -(2.0 ** 32), False), (-2 ** 31, False))
        self.assertEqual(q('q31', 0xCF800001, False), (-2 ** 31, True))

    def test_zeros_and_subnormals_give_zero(self):
        for kernel in f2q.FLOAT_KERNELS:
            for rounding in (False, True):
                for pattern in (0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000):
                    self.assertEqual(q(kernel, pattern, rounding), (0, False))

    def test_float16(self):
        def f16(value):
            return f2q.struct.unpack('<H', f2q.struct.pack('<e', value))[0]

        self.assertEqual(f2q.f16_to_q15(f16(0.75), False), (24576, False))
        self.assertEqual(f2q.f16_to_q15(f16(1000.5 / 32768), False), (1000, False))
        self.assertEqual(f2q.f16_to_q15(f16(1000.5 / 32768), True), (1001, False))
        self.assertEqual(f2q.f16_to_q15(f16(-1000.5 / 32768), True), (-1001, False))
        # From 1024 a float16 has no fraction bit: an odd value plus 0.5 rounds to the even neighbour.
        self.assertEqual(f2q.f16_to_q15(f16(1025.0 / 32768), False), (1025, False))
        self.assertEqual(f2q.f16_to_q15(f16(1025.0 / 32768), True), (1026, False))
        self.assertEqual(f2q.f16_to_q15(f16(1027.0 / 32768), True), (1028, False))
        self.assertEqual(f2q.f16_to_q15(f16(1.0), False), (32767, False))
        self.assertEqual(f2q.f16_to_q15(f16(-1.0), True), (-32768, False))
        # 0x3FFF * 32768 is 65504, the largest float16; 2.0 * 32768 overflows to infinity.
        self.assertEqual(f2q.f16_to_q15(0x3FFF, False), (32767, False))
        self.assertEqual(f2q.f16_to_q15(0x3FFF, True), (32767, False))
        self.assertEqual(f2q.f16_to_q15(0x4000, False), (32767, True))
        self.assertEqual(f2q.f16_to_q15(0xBFFF, False), (-32768, False))
        self.assertEqual(f2q.f16_to_q15(0xC000, True), (-32768, True))
        self.assertEqual(f2q.f16_to_q15(0x7E00, True), (0, True))
        # The largest subnormal float16 scales to just under 2.
        self.assertEqual(f2q.f16_to_q15(0x03FF, False), (1, False))
        self.assertEqual(f2q.f16_to_q15(0x03FF, True), (2, False))
        self.assertEqual(f2q.f16_to_q15(0x0001, True), (0, False))


class Inputs(unittest.TestCase):
    def test_pool_holds_the_stated_classes(self):
        self.assertEqual(len(POOL), 4262)
        self.assertTrue(all(0 <= b < 2 ** 32 for b in POOL))
        present = set(POOL)
        for pattern in (0, 0x80000000, 1, 0x80000001, 0x007FFFFF, f2q.INF_BITS, 0xFF800000, f2q.QNAN_BITS,
                        0x7F800001, 0x7F7FFFFF, BELOW_HALF, bits(1.0), bits(-1.0), 0x3F7FFFFF, 0x3F800001,
                        bits(2.0 ** 32), bits(256.0), bits(65536.0)):
            self.assertIn(pattern, present, hex(pattern))
        for shift in (7, 15, 31):
            below_tie = f2q.neighbours(bits(0.5 / 2.0 ** shift))[0]
            self.assertIn(below_tie, present)
            self.assertIn(below_tie | 0x80000000, present)
        # Every .5 tie of Q7, and both of its neighbours, on both sides of zero.
        for k in range(128):
            for pattern in f2q.neighbours(bits((k + 0.5) / 128.0)):
                self.assertIn(pattern, present)
                self.assertIn(pattern | 0x80000000, present)

    def test_neighbours_are_adjacent_values(self):
        self.assertEqual(f2q.neighbours(bits(1.0)), [0x3F7FFFFF, 0x3F800000, 0x3F800001])
        self.assertEqual(f2q.neighbours(bits(-1.0)), [0xBF800001, 0xBF800000, 0xBF7FFFFF])
        self.assertEqual(f2q.neighbours(0), [0x80000001, 0, 1])

    def test_each_kernel_reaches_its_limits_and_the_macro_shows(self):
        for kernel, (_, _, _, out) in f2q.FLOAT_KERNELS.items():
            hi, lo = 2 ** (out - 1) - 1, -2 ** (out - 1)
            plain = [f2q.float_to_q(kernel, b, False) for b in POOL]
            rounded = [f2q.float_to_q(kernel, b, True) for b in POOL]
            self.assertTrue({lo, -1, 0, 1, hi} <= {v for v, _ in plain}, kernel)
            self.assertTrue(any(undefined for _, undefined in plain))
            self.assertGreater(sum(a != b for a, b in zip(plain, rounded)), 100, kernel)

    def test_inputs_separate_the_scalar_arithmetic_from_vcvta(self):
        # What the earlier Helium loops returned: the scaled value to nearest, ties away from zero.
        def vcvta(kernel, pattern):
            shift, _, _, out = f2q.FLOAT_KERNELS[kernel]
            v = f2q.scaled(f2q.f32_from_bits(pattern), shift, False, 'f')
            if math.isnan(v):
                return 0
            hi, lo = 2 ** (out - 1) - 1, -2 ** (out - 1)
            if math.isinf(v):
                return hi if v > 0 else lo
            nearest = int(math.floor(abs(Fraction(v)) + Fraction(1, 2)))
            return min(max(nearest if v > 0 else -nearest, lo), hi)

        for kernel, (shift, _, _, _) in f2q.FLOAT_KERNELS.items():
            for rounding, least in ((False, 100), (True, 2)):
                differing = [b for b in POOL if vcvta(kernel, b) != f2q.float_to_q(kernel, b, rounding)[0]]
                self.assertGreaterEqual(len(set(differing)), least, (kernel, rounding))
            # With the macro they are the inputs where adding 0.5 is not rounding to nearest.
            below_tie = f2q.neighbours(bits(0.5 / 2.0 ** shift))[0]
            self.assertIn(below_tie, differing)
            self.assertIn(below_tie | 0x80000000, differing)


class Plan(unittest.TestCase):
    def test_block_sizes(self):
        self.assertEqual(f2q.SIZES, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255))
        self.assertEqual([n for n, _ in f2q.plan(len(POOL), f2q.step)], list(f2q.SIZES))
        self.assertEqual([n for n, _ in f2q.plan(f2q.F16_POOL, f2q.f16_step)], list(f2q.SIZES))

    def test_starts_cover_the_pool_and_stay_inside_it(self):
        for size, stride in ((len(POOL), f2q.step), (f2q.F16_POOL, f2q.f16_step)):
            for n, s in f2q.plan(size, stride):
                blocks = f2q.starts(n, s, size)
                self.assertEqual(blocks[0], 0)
                self.assertTrue(all(a < b for a, b in zip(blocks, blocks[1:])))
                self.assertEqual(blocks[-1], size - n)
                if n:
                    covered = set()
                    for start in blocks:
                        covered.update(range(start, start + n))
                    self.assertEqual(len(covered), size, (n, s))

    def test_every_float32_input_meets_the_loop_and_the_tail_of_each_kernel(self):
        size = len(POOL)
        for lanes in (4, 8, 16):
            in_loop, in_tail = set(), set()
            for n, s in f2q.plan(size, f2q.step):
                for start in f2q.starts(n, s, size):
                    split = n - n % lanes
                    in_loop.update(range(start, start + split))
                    in_tail.update(range(start + split, start + n))
            self.assertEqual(len(in_loop), size, lanes)
            self.assertEqual(len(in_tail), size, lanes)

    def test_case_count(self):
        self.assertEqual(f2q.case_count(len(POOL), f2q.step), 15857)
        self.assertEqual(f2q.case_count(f2q.F16_POOL, f2q.f16_step), 204148)
        self.assertEqual(f2q.total_cases(POOL), 251719)


class Header(unittest.TestCase):
    def test_tables_match_the_model(self):
        text = f2q.header(POOL, True, 'helium-rounding')
        self.assertIn('#define F2Q_IMAGE "helium-rounding"\n#define F2Q_HELIUM 1\n#define F2Q_ROUNDING 1\n', text)
        self.assertIn(f'#define F2Q_POOL {len(POOL)}U', text)
        self.assertIn(f'static const q7_t F2Q_EXPECTED_Q7[{len(POOL)}]', text)
        self.assertIn('static const q15_t F2Q_EXPECTED_F16[65536]', text)
        self.assertIn('static const uint8_t F2Q_UNDEFINED_F16[8192]', text)
        scalar = f2q.header(POOL, False, 'scalar')
        self.assertIn('#define F2Q_HELIUM 0\n#define F2Q_ROUNDING 0\n', scalar)
        self.assertNotEqual(text.split('F2Q_EXPECTED_Q15')[1], scalar.split('F2Q_EXPECTED_Q15')[1])


class FrameworkSuites(unittest.TestCase):
    """The patterns of the SupportExactF32 and SupportExactF16 framework suites."""

    def test_committed_patterns_are_the_model_s(self):
        for suite in (suite32, suite16):
            files = suite.patterns()
            folder = Path(suite.FOLDER)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(files), suite.__name__)
            for name, text in files.items():
                self.assertEqual((folder / name).read_text(), text, f'{name}: rerun {suite.__name__}.py')

    def test_every_input_has_a_defined_c_cast_in_both_builds(self):
        values = suite32.inputs()
        self.assertEqual(len(values), 512)
        for b in values:
            for kernel in f2q.FLOAT_KERNELS:
                for rounding in (False, True):
                    self.assertFalse(f2q.float_to_q(kernel, b, rounding)[1], (hex(b), kernel, rounding))
        values = suite16.inputs()
        self.assertEqual(len(values), 370)
        for b in values:
            for rounding in (False, True):
                self.assertFalse(f2q.f16_to_q15(b, rounding)[1], (hex(b), rounding))

    def test_inputs_reach_the_limits_and_the_ties(self):
        values = set(suite32.inputs())
        for pattern in (0, 0x80000000, 1, 0x007FFFFF, BELOW_HALF, bits(1.0), bits(-1.0), 0x3F7FFFFF, 0x3F800001,
                        bits(255.0), bits((2 ** 23 + 1) / 2.0 ** 31)):
            self.assertIn(pattern, values, hex(pattern))
        for kernel, (shift, _, _, out) in f2q.FLOAT_KERNELS.items():
            self.assertIn(f2q.neighbours(bits(0.5 / 2.0 ** shift))[0], values)
            got = {f2q.float_to_q(kernel, b, False)[0] for b in values}
            self.assertTrue({-2 ** (out - 1), -1, 0, 1, 2 ** (out - 1) - 1} <= got, kernel)
        values = set(suite16.inputs())
        for pattern in (0, 0x8000, 1, 0x03FF, 0x3C00, 0xBC00, 0x3FFF, 0xBFFF, 0x2801):
            self.assertIn(pattern, values, hex(pattern))
        self.assertTrue({-32768, -1, 0, 1, 32767} <= {f2q.f16_to_q15(b, False)[0] for b in values})

    def test_the_two_builds_and_vcvta_differ_on_the_inputs(self):
        values = suite32.inputs()
        plan = suite32.rows(len(values))
        for kernel in suite32.KERNELS:
            plain = suite32.references(kernel, values, plan, False)
            rounded = suite32.references(kernel, values, plan, True)
            self.assertEqual(len(plain), 8883)
            self.assertGreater(sum(a != b for a, b in zip(plain, rounded)), 1000, kernel)
        values = suite16.inputs()
        plan = suite32.rows(len(values))
        plain, rounded = (suite16.references(values, plan, r) for r in (False, True))
        self.assertEqual(len(plain), 6373)
        self.assertGreater(sum(a != b for a, b in zip(plain, rounded)), 1000)

    def test_blocks_reach_the_loop_and_the_tail_of_every_kernel(self):
        self.assertEqual(suite32.SIZES, (0, 1, 3, 4, 7, 8, 15, 16, 17, 33))
        for count, lanes_list in ((len(suite32.inputs()), (4, 8, 16)), (len(suite16.inputs()), (8,))):
            plan = suite32.rows(count)
            self.assertEqual(sorted({n for n, _ in plan}), list(suite32.SIZES))
            self.assertTrue(all(0 <= start and start + n <= count for n, start in plan))
            self.assertLessEqual(max(n for n, _ in plan), 64)
            for lanes in lanes_list:
                in_loop, in_tail = set(), set()
                for n, start in plan:
                    split = n - n % lanes
                    in_loop.update(range(start, start + split))
                    in_tail.update(range(start + split, start + n))
                self.assertEqual((len(in_loop), len(in_tail)), (count, count), lanes)
        self.assertEqual(len(suite32.rows(512)), 1300)

    def test_pattern_file_format(self):
        self.assertEqual(suite32.render('q7', [-128, 127, -1], ['a', 'b', 'c']),
                         'B\n3\n// a\n0x80\n// b\n0x7F\n// c\n0xFF\n')
        self.assertEqual(suite32.render('q15', [-32768], ['m']), 'H\n1\n// m\n0x8000\n')
        self.assertEqual(suite32.render('q31', [-1], ['m']), 'W\n1\n// m\n0xFFFFFFFF\n')
        self.assertEqual(suite32.render('f32', [0x3F800000], ['1.0']), 'W\n1\n// 1.0\n0x3F800000\n')


class Build(unittest.TestCase):
    def test_scalar_float16_kernel_is_built_with_mve_code_generation(self):
        flags = ['--target=arm-none-eabihf', '-mcpu=cortex-m55+nomve', '-mthumb', '-O3', '-DARM_MATH_ROUNDING']
        self.assertEqual(f2q.scalar_f16_flags(flags),
                         ['--target=arm-none-eabihf', '-mcpu=cortex-m55', '-mthumb', '-O3', '-DARM_MATH_ROUNDING',
                          '-DARM_MATH_AUTOVECTORIZE'])
        self.assertEqual(flags[1], '-mcpu=cortex-m55+nomve')

    def test_images(self):
        self.assertEqual([(image, rounding) for image, _, rounding in f2q.BUILDS],
                         [('helium', False), ('helium-rounding', True), ('scalar', False), ('scalar-rounding', True)])
        self.assertEqual({cpu for image, cpu, _ in f2q.BUILDS if image.startswith('helium')}, {'cortex-m55'})
        self.assertEqual({cpu for image, cpu, _ in f2q.BUILDS if image.startswith('scalar')}, {'cortex-m55+nomve'})


class Control(unittest.TestCase):
    PASS = 'PASS: 251719 float-to-Q cases ({})'
    KERNELS = ['arm_float_to_q15', 'arm_float_to_q7']

    def verdict(self, image, lines):
        return f2q.control_verdict(image, '\n'.join(lines), self.KERNELS, self.PASS.format(image))

    def test_helium_image_must_report_every_replaced_kernel(self):
        fails = ['FAIL: arm_float_to_q7 12 of 15857 cases (40 elements)',
                 'FAIL: arm_float_to_q15 9 of 15857 cases (31 elements)', 'FAIL: 2 of 4 kernels (helium)']
        self.assertIsNone(self.verdict('helium', fails))
        self.assertIsNone(self.verdict('helium-rounding', fails))
        self.assertEqual(self.verdict('helium', fails[1:]), 'no failure reported for arm_float_to_q7')
        self.assertEqual(self.verdict('helium', fails + [self.PASS.format('helium')]), 'reported PASS')
        self.assertEqual(self.verdict('helium', [self.PASS.format('helium')]),
                         'no failure reported for arm_float_to_q15, arm_float_to_q7')
        # An element line alone is not a kernel's verdict.
        self.assertIsNotNone(self.verdict('helium', ['FAIL: arm_float_to_q7 n=1 start=0 i=0 in=0x0 got 1 expected 0',
                                                     fails[1]]))

    def test_scalar_image_must_pass(self):
        self.assertIsNone(self.verdict('scalar', ['INFO: arm_float_to_q31 3 elements', self.PASS.format('scalar')]))
        self.assertEqual(self.verdict('scalar', []), 'did not pass')
        self.assertEqual(self.verdict('scalar-rounding', [self.PASS.format('scalar')]), 'did not pass')
        self.assertEqual(self.verdict('scalar', ['FAIL: arm_float_to_q7 1 of 9 cases (1 elements)',
                                                 self.PASS.format('scalar')]), 'did not pass')


if __name__ == '__main__':
    unittest.main()
