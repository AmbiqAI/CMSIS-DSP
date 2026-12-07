#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for run_mve_jensenshannon_special.py:
python3 -m unittest Testing/Regression/test_run_mve_jensenshannon_special.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_jensenshannon_special as js  # noqa: E402

HASHES = ('INFO: arm_jensenshannon_distance_f16 exact reference hash 0xA67F0E38\n'
          'INFO: arm_jensenshannon_distance_f32 exact reference hash 0x4BBC2060\n')


def image(name, body=None):
    return HASHES + (js.pass_line(name) if body is None else body) + '\n'


def control_lines(counts=None, ordinary=0, kinds=js.TYPES):
    counts = counts or js.CONTROL_FAILURES
    return '\n'.join(f'FAIL: {js.FUNCTIONS[k]} {counts[k][0]} of 2000 exact calls ({counts[k][1]} returned 0), '
                     f'{ordinary} of 203 ordinary calls' for k in kinds)


class Verdict(unittest.TestCase):
    def test_pass_needs_both_images_and_matching_hashes(self):
        logs = {'helium': image('helium'), 'scalar': image('scalar')}
        self.assertEqual(js.run_verdict(logs, []), [])
        self.assertTrue(js.run_verdict({**logs, 'scalar': image('helium')}, []))
        self.assertTrue(js.run_verdict({**logs, 'helium': js.pass_line('helium')}, []))
        self.assertTrue(js.run_verdict({**logs, 'helium': image('helium') + 'FAIL: HardFault (helium)\n'}, []))
        other = logs['scalar'].replace('0x4BBC2060', '0x4BBC2061')
        self.assertEqual(js.run_verdict({**logs, 'scalar': other}, []),
                         ['the images disagree on the reference of the exact calls'])

    def test_control_expects_the_pinned_failures_of_the_replaced_kernels(self):
        scalar = image('scalar')
        for kinds in (('f16',), ('f32',), js.TYPES):
            helium = image('helium', control_lines(kinds=kinds))
            self.assertEqual(js.run_verdict({'helium': helium, 'scalar': scalar}, list(kinds)), [])
        wrong = {'f16': (551, 183), 'f32': (919, 919)}
        cases = [control_lines(wrong), control_lines(ordinary=1), control_lines(kinds=('f16',)),
                 control_lines() + '\nFAIL: HardFault (helium)', js.pass_line('helium'),
                 control_lines() + '\n' + js.pass_line('helium')]
        for body in cases:
            self.assertTrue(js.run_verdict({'helium': image('helium', body), 'scalar': scalar}, list(js.TYPES)),
                            body)
        self.assertTrue(js.run_verdict({'helium': image('helium', control_lines()),
                                        'scalar': image('scalar', control_lines())}, list(js.TYPES)))


class Cases(unittest.TestCase):
    def test_header_and_counts(self):
        text = js.header()
        for kind in js.TYPES:
            tag = kind.upper()
            self.assertIn(f'#define JSS_{tag}_PAIR_COUNT {len(js.PAIRS[kind])}U', text)
            self.assertTrue(any(e == 0 for _, _, e in js.PAIRS[kind]))
            self.assertEqual(len({(a, b) for a, b, _ in js.PAIRS[kind]}), len(js.PAIRS[kind]))
        per_pair = sum(min(n, js.ALL_POSITIONS) if n <= js.ALL_POSITIONS else len(js.LONG_POSITIONS)
                       for n in js.SIZES)
        self.assertEqual(js.call_count('f32'), len(js.PLAIN_SIZES) + per_pair * len(js.PAIRS['f32']))
        self.assertEqual(js.pass_line('helium'), 'PASS: 3258 Jensen-Shannon calls (helium)')
        self.assertTrue(all(p < n for n in js.SIZES if n > js.ALL_POSITIONS for p in js.LONG_POSITIONS))

    def test_base_rows_are_ordinary_probabilities(self):
        for kind in js.TYPES:
            rows = js.base_rows(kind)
            self.assertEqual(len(rows), js.BASE_ROWS)
            for a, b in rows:
                for bits in a + b:
                    value = js.struct.unpack(js.PACK[kind][0], js.struct.pack(js.PACK[kind][1], bits))[0]
                    self.assertTrue(0.04 < value < 1.0)


if __name__ == '__main__':
    unittest.main()
