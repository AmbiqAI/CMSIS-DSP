#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the case plan and log matching of run_mve_cfft_q15_unaligned.py:
python3 -m unittest Testing/Regression/test_run_mve_cfft_q15_unaligned.py"""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mve_cfft_q15_unaligned as cf  # noqa: E402


class Plan(unittest.TestCase):
    def test_every_length_runs_both_directions_aligned_and_unaligned(self):
        self.assertEqual(cf.LENGTHS, (16, 32, 64, 128, 256, 512, 1024, 2048, 4096))
        self.assertEqual(cf.CALLS, 9 * 2 * 2 * 2)

    def test_builds_cover_the_helium_and_dsp_paths(self):
        self.assertEqual([b[1] for b in cf.BUILDS], ['cortex-m55', 'cortex-m55+nomve'])
        self.assertEqual([b[2] for b in cf.BUILDS], ['helium', 'dsp'])


class FaultLine(unittest.TestCase):
    def test_accepts_both_fault_forms_the_image_prints(self):
        # The UNALIGNED UsageFault (hardware and FVP), and a guard hit should
        # a faulting kernel overrun the buffer instead on some implementation.
        for line in ('FAULT: CFFT Q15 forward len 16 brev 0 offset 2 UFSR 0x0100 PC 0x00000632',
                     'FAULT: CFFT Q15 inverse len 4096 brev 1 offset 2 guard MMFAR 0x700306c0 PC 0x000009a4'):
            self.assertTrue(re.fullmatch(cf.FAULT_LINE, line), line)

    def test_rejects_an_aligned_fault_and_other_lines(self):
        for line in ('FAULT: CFFT Q15 forward len 16 brev 0 offset 0 UFSR 0x0100 PC 0x00000632',
                     'FAIL: 36 of 72 CFFT Q15 calls faulted (helium)',
                     'PASS: 72 CFFT Q15 alignment calls (helium)'):
            self.assertFalse(re.fullmatch(cf.FAULT_LINE, line), line)


def fault(direction, length, brev, offset, guard=False, ufsr='0100'):
    kind = 'guard MMFAR 0x700306c0' if guard else f'UFSR 0x{ufsr}'
    return f'FAULT: CFFT Q15 {direction} len {length} brev {brev} offset {offset} {kind} PC 0x00000632'


def control_log(source_override, aligned_guards=False):
    lines = [fault(d, n, b, 2) for d, n, b in sorted(cf.expected_unaligned(source_override))]
    if aligned_guards:
        lines += [fault(d, n, b, 0, guard=True) for d, n, b in sorted(cf.expected_unaligned(True))]
    return lines + [f'FAIL: {len(lines)} of {cf.CALLS} CFFT Q15 calls faulted (helium)']


class ControlVerdict(unittest.TestCase):
    def test_accepts_the_logs_of_each_control(self):
        # Fork kernel before the fix: 36 unaligned faults. Upstream: plus 36 aligned guard faults.
        self.assertIsNone(cf.control_verdict(control_log(True), True))
        self.assertIsNone(cf.control_verdict(control_log(True, aligned_guards=True), True))
        self.assertIsNone(cf.control_verdict(control_log(False), False))
        self.assertEqual(len(cf.expected_unaligned(True)), 36)
        self.assertEqual(len(cf.expected_unaligned(False)), 18)

    def refuses(self, lines, source_override=True):
        self.assertIsNotNone(cf.control_verdict(lines, source_override), lines[-3:])

    def test_refuses_a_single_or_a_missing_fault(self):
        self.refuses([fault('forward', 16, 0, 2), 'FAIL: 1 of 72 CFFT Q15 calls faulted (helium)'])
        lines = control_log(True)
        del lines[0]
        self.refuses(lines[:-1] + ['FAIL: 35 of 72 CFFT Q15 calls faulted (helium)'])
        self.refuses(['FAIL: 0 of 72 CFFT Q15 calls faulted (helium)'])
        self.refuses(control_log(True), source_override=False)

    def test_refuses_a_guard_fault_alone_where_unaligned_is_expected(self):
        lines = control_log(True)
        lines[0] = fault('forward', 16, 0, 2, guard=True)
        self.refuses(lines)
        lines = control_log(True)
        lines[0] = fault('forward', 16, 0, 2, ufsr='0001')
        self.refuses(lines)

    def test_refuses_duplicate_and_unexpected_faults(self):
        lines = control_log(True)
        self.refuses([lines[0]] + lines[:-1] + ['FAIL: 37 of 72 CFFT Q15 calls faulted (helium)'])
        self.refuses(control_log(False, aligned_guards=True), source_override=False)
        lines = control_log(True)
        self.refuses(lines[:-1] + [fault('forward', 16, 0, 0)] + ['FAIL: 37 of 72 CFFT Q15 calls faulted (helium)'])
        self.refuses(lines[:-1] + [fault('forward', 8, 0, 2)] + ['FAIL: 37 of 72 CFFT Q15 calls faulted (helium)'])
        self.refuses(lines[:-1] + ['FAULT: something else'] + lines[-1:])

    def test_refuses_a_summary_that_disagrees_or_other_verdicts(self):
        lines = control_log(True)
        self.refuses(lines[:-1] + ['FAIL: 72 of 72 CFFT Q15 calls faulted (helium)'])
        self.refuses(lines[:-1])
        self.refuses(lines + ['FAIL: the kernel touched a guard (MMFAR 0x700306c0, arena 0x70028680)'])
        self.refuses(lines + ['PASS: 72 CFFT Q15 alignment calls (helium)'])


if __name__ == '__main__':
    unittest.main()
