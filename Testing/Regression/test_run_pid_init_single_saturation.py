#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-side tests: python3 -m unittest Testing/Regression/test_run_pid_init_single_saturation.py"""
import itertools
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pid_init_single_saturation as pid


class ModelTests(unittest.TestCase):
    def test_directed_cases_and_one_final_saturation(self):
        for bits, quarter, nine_tenths in ((16, 8192, 29491), (32, 536870912, 1932735283)):
            lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            d1a, d1b, d2 = pid.cases(bits)[:3]
            self.assertEqual(d1a, (3 * quarter, 3 * quarter, -3 * quarter,
                                   3 * quarter, 3 * quarter, -3 * quarter))
            self.assertEqual(d1b, (-nine_tenths, 0, 3 * quarter,
                                   3 * quarter - nine_tenths,
                                   nine_tenths - 6 * quarter, 3 * quarter))
            self.assertEqual(d2, (0, 0, -2 * quarter, -2 * quarter, hi, -2 * quarter))
            self.assertEqual([x[0] for x in pid.directed_cases(bits)[:3]], ["D1", "D1", "D2"])
            self.assertEqual([x[1:] for x in pid.directed_cases(bits)[3:]],
                             list(itertools.product((hi, lo), repeat=3)))
            # A1 must saturate after negation, including the unrepresentable -lo.
            self.assertEqual(pid.model(lo, 0, 0, bits), (lo, hi, 0))
            self.assertEqual(pid.model(hi, hi, hi, bits), (hi, lo, hi))
            self.assertEqual(pid.model(lo, lo, lo, bits), (lo, hi, lo))
            self.assertNotEqual(pid.saturate(pid.saturate(6 * quarter, bits) - 3 * quarter, bits), d1a[3])
            self.assertNotEqual(-pid.saturate(pid.saturate(6 * quarter, bits) - nine_tenths, bits), d1b[4])

    def test_complete_edges_and_deterministic_sweep(self):
        for bits in (16, 32):
            lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            edges = (lo, lo + 1, -(1 << (bits - 2)), -1, 0, 1,
                     1 << (bits - 2), hi - 1, hi)
            rows = pid.cases(bits)
            self.assertEqual(rows, pid.cases(bits))
            directed = len(pid.directed_cases(bits))
            self.assertEqual(directed, 11)
            self.assertEqual(len(rows), directed + 9 ** 3 + pid.RANDOM_CASES)
            self.assertEqual([r[:3] for r in rows[directed:directed + 9 ** 3]],
                             list(itertools.product(edges, repeat=3)))
            for kp, ki, kd, a0, a1, a2 in rows:
                self.assertEqual((a0, a1, a2), pid.model(kp, ki, kd, bits))
                self.assertTrue(all(lo <= x <= hi for x in (kp, ki, kd, a0, a1, a2)))

    def test_header_handles_int32_min_without_overflowing_literal(self):
        text = pid.header([(-2147483648, 0, 0, -2147483648, 2147483647, 0)],
                          [(0, 0, 0, 0, 0, 0)])
        self.assertIn("(-2147483647 - 1)", text)
        self.assertIn("Q31_CASES", text)
        self.assertIn("Q15_CASES", text)
        self.assertIn('PID_DIRECTED_LABELS[] = {"D1", "D1", "D2"', text)


class RunnerTests(unittest.TestCase):
    def test_strict_console_contract(self):
        good = "PASS: 5008 PID initialization cases (dsp)\n"
        fail = "FAIL: q31 D1 flag=0 A0 case=0 kp=1 ki=2 kd=3\n"
        self.assertTrue(pid.accepted(good, 0, "dsp", 5008, False))
        for log, code in ((good, 1), (good + "FAIL: q15 wrong\n", 0),
                          (good.replace("(dsp)", "(plain)"), 0), (good * 2, 0)):
            self.assertFalse(pid.accepted(log, code, "dsp", 5008, False))
        self.assertTrue(pid.accepted(fail, 0, "dsp", 5008, True))
        for log, code in ((fail, 1), ("FAIL: q15 D1 flag=0 A0 case=0 kp=1\n", 0),
                          (fail.replace("D1", "D2"), 0), (fail + good, 0),
                          (fail.replace("flag=0", "flag=1"), 0),
                          (fail.replace(" A0 ", " other "), 0)):
            self.assertFalse(pid.accepted(log, code, "dsp", 5008, True))

    def run_mocked(self, control=False, bad_image=None):
        commands = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            if "-a" not in cmd:
                return subprocess.CompletedProcess(cmd, 0)
            image = Path(cmd[cmd.index("-a") + 1]).parent.name
            if control:
                log = "FAIL: q31 D1 flag=0 A0 case=0 kp=1 ki=1 kd=-1\n"
            else:
                log = f"PASS: 5008 PID initialization cases ({image})\n"
            if image == bad_image:
                log = "unexpected model output\n"
            return subprocess.CompletedProcess(cmd, 0, log, "")

        args = ["--cmsis-core", "/core", "--cortex-dfp", "/dfp", "--fvp", "/fvp",
                "--build-dir", "/build", "--compiler", "clang"]
        if control:
            args += ["--source", "/upstream/arm_pid_init_q31.c"]
        with patch.object(Path, "mkdir"), patch.object(Path, "write_text"), \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(pid.subprocess, "run", side_effect=fake_run):
            result = pid.main(args)
        return result, commands

    def test_build_matrix_and_source_override(self):
        for control in (False, True):
            result, commands = self.run_mocked(control)
            self.assertEqual(result, 0)
            compilations = [c for c in commands if "-c" in c]
            self.assertEqual(len(compilations), 12)
            for (image, cpu, be), group in zip(pid.BUILDS,
                                               (compilations[i:i + 4] for i in range(0, 12, 4))):
                for cmd in group:
                    self.assertIn("--target=arm-none-eabihf", cmd)
                    self.assertIn("-mcpu=" + cpu, cmd)
                    self.assertEqual("-DARM_MATH_BIG_ENDIAN" in cmd, be)
                    self.assertIn(f"-DPID_EXPECT_DSP={int(image != 'plain')}", cmd)
                self.assertEqual(group[0][group[0].index("-c") + 1],
                                 "/upstream/arm_pid_init_q31.c" if control else
                                 str(pid.REPO / "Source/ControllerFunctions/arm_pid_init_q31.c"))
            self.assertEqual(len([c for c in commands if "-a" in c]), 3)

    def test_failure_in_any_image_fails_run(self):
        for control in (False, True):
            for image, _, _ in pid.BUILDS:
                self.assertEqual(self.run_mocked(control, image)[0], 1)


if __name__ == "__main__":
    unittest.main()
