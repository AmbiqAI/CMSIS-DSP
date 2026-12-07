#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case plan and log matching of run_mve_cfft_f16_unaligned.py:
python3 -m unittest Testing/Regression/test_run_mve_cfft_f16_unaligned.py"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_cfft_f16_unaligned as cf  # noqa: E402


def fault(direction, length, brev, offset, guard=False, ufsr='0100'):
    kind = 'guard MMFAR 0x700306c0' if guard else f'UFSR 0x{ufsr}'
    return f'FAULT: CFFT F16 {direction} len {length} brev {brev} offset {offset} {kind} PC 0x00000632'


def control_log(aligned_guards=False):
    lines = [fault(d, n, b, 2) for d, n, b in sorted(cf.EXPECTED_UNALIGNED)]
    if aligned_guards:
        lines += [fault(d, n, b, 0, guard=True) for d, n, b in sorted(cf.EXPECTED_UNALIGNED)]
    return lines + [f'FAIL: {len(lines)} of {cf.CALLS} CFFT F16 calls faulted (helium)']


class Plan(unittest.TestCase):
    def test_every_length_runs_both_directions_flags_and_alignments(self):
        self.assertEqual(cf.LENGTHS, (16, 32, 64, 128, 256, 512, 1024, 2048, 4096))
        self.assertEqual(cf.CALLS, 72)
        self.assertEqual(len(cf.EXPECTED_UNALIGNED), 36)


class PassVerdict(unittest.TestCase):
    def test_pass_needs_the_exact_line_and_nothing_else(self):
        self.assertTrue(cf.pass_verdict(f'boot\nCASE: len 16 forward brev 0 hash 0x1\n{cf.PASS}\r\n', 0))
        self.assertFalse(cf.pass_verdict(f'{cf.PASS}\n', 1))
        self.assertFalse(cf.pass_verdict('', 0))
        self.assertFalse(cf.pass_verdict('PASS: 71 CFFT F16 alignment calls (helium)\n', 0))
        self.assertFalse(cf.pass_verdict(f'{fault("forward", 16, 0, 2)}\n{cf.PASS}\n', 0))
        self.assertFalse(cf.pass_verdict(f'FAIL: CFFT F16 forward len 16 is off\n{cf.PASS}\n', 0))
        self.assertFalse(cf.pass_verdict(f'{cf.PASS}\n{cf.PASS}\n', 0))


class ControlVerdict(unittest.TestCase):
    def refuses(self, lines):
        self.assertIsNotNone(cf.control_verdict(lines), lines[-3:])

    def test_accepts_the_kernel_before_the_fix_and_upstream(self):
        # Fork kernel before the fix: 36 unaligned faults. Upstream: plus 36 aligned guard faults.
        self.assertIsNone(cf.control_verdict(control_log()))
        self.assertIsNone(cf.control_verdict(control_log(aligned_guards=True)))

    def test_refuses_a_missing_or_a_single_fault(self):
        self.refuses([fault('forward', 16, 0, 2), 'FAIL: 1 of 72 CFFT F16 calls faulted (helium)'])
        lines = control_log()
        self.refuses(lines[1:-1] + ['FAIL: 35 of 72 CFFT F16 calls faulted (helium)'])
        self.refuses(['FAIL: 0 of 72 CFFT F16 calls faulted (helium)'])

    def test_refuses_other_fault_kinds(self):
        lines = control_log()
        lines[0] = fault('forward', 16, 0, 2, guard=True)
        self.refuses(lines)
        lines = control_log()
        lines[0] = fault('forward', 16, 0, 2, ufsr='0001')
        self.refuses(lines)
        lines = control_log()
        self.refuses(lines[:-1] + [fault('forward', 16, 0, 0)] + ['FAIL: 37 of 72 CFFT F16 calls faulted (helium)'])

    def test_refuses_duplicate_and_unexpected_faults(self):
        lines = control_log()
        self.refuses([lines[0]] + lines[:-1] + ['FAIL: 37 of 72 CFFT F16 calls faulted (helium)'])
        self.refuses(lines[:-1] + [fault('forward', 8, 0, 2)] + ['FAIL: 37 of 72 CFFT F16 calls faulted (helium)'])
        self.refuses(lines[:-1] + ['FAULT: something else'] + lines[-1:])
        self.refuses(lines[:-1] + [fault('forward', 16, 0, 0, guard=True)] * 2
                     + ['FAIL: 38 of 72 CFFT F16 calls faulted (helium)'])

    def test_refuses_a_summary_that_disagrees_or_other_verdicts(self):
        lines = control_log()
        self.refuses(lines[:-1] + ['FAIL: 72 of 72 CFFT F16 calls faulted (helium)'])
        self.refuses(lines[:-1])
        self.refuses(lines + ['FAIL: the kernel touched a guard (MMFAR 0x700306c0, arena 0x70028680)'])
        self.refuses(lines + [cf.PASS])


if __name__ == '__main__':
    unittest.main()
