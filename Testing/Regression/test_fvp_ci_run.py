#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fvp_ci_run.py: python3 -m unittest Testing/Regression/test_fvp_ci_run.py"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fvp_ci_plan as plan  # noqa: E402
import fvp_ci_run as driver  # noqa: E402

SIN_COS = {'name': 'mve_sin_cos_q31', 'script': 'run_mve_sin_cos_q31.py', 'args': [], 'opts': ['O2', 'O3'],
           'compilers': ['gcc', 'clang'], 'control': ['--source', '@Source/ControllerFunctions/arm_sin_cos_q31.c']}
MATVEC = {'name': 'mve_matvec_tail_fixed', 'script': 'run_mve_matvec_tail_fixed.py', 'args': ['--datatype', 'q7'],
          'opts': ['default'], 'compilers': ['gcc'], 'control': None}


class Driver(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        for d in ('core', 'dfp', 'upstream'):
            (self.tmp / d).mkdir()
        for f in ('fvp', 'clang'):
            (self.tmp / f).write_text('')
        self.calls = []

    def argv(self, runners, clang=True, upstream=True):
        argv = ['--runners', json.dumps(runners), '--cmsis-core', str(self.tmp / 'core'),
                '--cortex-dfp', str(self.tmp / 'dfp'), '--fvp', str(self.tmp / 'fvp'),
                '--build-root', str(self.tmp / 'build')]
        if clang:
            argv += ['--atfe-clang', str(self.tmp / 'clang')]
        if upstream:
            argv += ['--upstream', str(self.tmp / 'upstream')]
        return argv

    def main(self, argv, failing=()):
        def fake(command, cwd):
            self.calls.append(command)
            self.assertEqual(cwd, driver.REPO)
            label = command[command.index('--build-dir') + 1]
            return subprocess.CompletedProcess(command, 1 if any(label.endswith(f) for f in failing) else 0)
        out = io.StringIO()
        with mock.patch.object(driver.subprocess, 'run', side_effect=fake), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()):
            code = driver.main(argv)
        return code, out.getvalue()

    def common(self):
        return ['--cmsis-core', str(self.tmp / 'core'), '--cortex-dfp', str(self.tmp / 'dfp'),
                '--fvp', str(self.tmp / 'fvp')]

    def test_builds_and_control_arguments(self):
        code, out = self.main(self.argv([SIN_COS]))
        self.assertEqual(code, 0)
        script = [sys.executable, str(driver.HERE / 'run_mve_sin_cos_q31.py')]
        build = self.tmp / 'build/mve_sin_cos_q31'
        gcc = ['--compiler', 'arm-none-eabi-gcc']
        clang = ['--compiler', str(self.tmp / 'clang'), '--linker', 'arm-none-eabi-gcc']
        self.assertEqual(self.calls, [
            script + self.common() + gcc + ['--opt', 'O2', '--build-dir', str(build / 'gcc-O2')],
            script + self.common() + gcc + ['--opt', 'O3', '--build-dir', str(build / 'gcc-O3')],
            script + self.common() + clang + ['--opt', 'O2', '--build-dir', str(build / 'clang-O2')],
            script + self.common() + clang + ['--opt', 'O3', '--build-dir', str(build / 'clang-O3')],
            script + self.common() + ['--source', str(self.tmp / 'upstream' / SIN_COS['control'][1][1:]),
                                      '--build-dir', str(build / 'control')]])
        self.assertIn('::group::mve_sin_cos_q31\n', out)
        self.assertIn('::endgroup::\n', out)
        self.assertIn('PASS mve_sin_cos_q31: gcc O2, gcc O3, clang O2, clang O3, control\n', out)
        self.assertIn('1 of 1 runners passed', out)

    def test_default_opt_args_and_no_control(self):
        code, out = self.main(self.argv([MATVEC], clang=False, upstream=False))
        self.assertEqual(code, 0)
        build = self.tmp / 'build/mve_matvec_tail_fixed/gcc-default'
        self.assertEqual(self.calls, [[sys.executable, str(driver.HERE / 'run_mve_matvec_tail_fixed.py')]
                                      + self.common() + ['--datatype', 'q7', '--compiler', 'arm-none-eabi-gcc',
                                                         '--build-dir', str(build)]])
        self.assertIn('PASS mve_matvec_tail_fixed: gcc default\n', out)

    def test_control_replaces_only_leading_at(self):
        runner = dict(MATVEC, control=['--datatype', 'q15', '--matrix-source', '@Source/a@b.c', '--tag', 'x@y', '@'])
        self.main(self.argv([runner], clang=False))
        upstream = str(self.tmp / 'upstream')
        self.assertEqual(self.calls[-1][2:], self.common() + [
            '--datatype', 'q7', '--datatype', 'q15', '--matrix-source', upstream + '/Source/a@b.c', '--tag', 'x@y',
            upstream + '/', '--build-dir', str(self.tmp / 'build/mve_matvec_tail_fixed/control')])

    def test_continues_after_a_failure_and_exits_nonzero(self):
        code, out = self.main(self.argv([SIN_COS, MATVEC]), failing=('gcc-O2', 'control'))
        self.assertEqual(code, 1)
        self.assertEqual(len(self.calls), 6)
        self.assertIn('::error::FAIL mve_sin_cos_q31: gcc O2, control (of gcc O2, gcc O3, clang O2, clang O3, '
                      'control)\n', out)
        self.assertIn('PASS mve_matvec_tail_fixed: gcc default\n', out)
        self.assertIn('1 of 2 runners passed', out)

    def test_a_failed_second_runner_fails_the_shard(self):
        code, out = self.main(self.argv([SIN_COS, MATVEC]), failing=('gcc-default',))
        self.assertEqual(code, 1)
        self.assertIn('::error::FAIL mve_matvec_tail_fixed: gcc default', out)

    def test_a_script_that_cannot_start_is_a_failure(self):
        def broken(command, cwd):
            raise OSError('no interpreter')
        out = io.StringIO()
        with mock.patch.object(driver.subprocess, 'run', side_effect=broken), contextlib.redirect_stdout(out):
            self.assertEqual(driver.main(self.argv([MATVEC], clang=False)), 1)
        self.assertIn('FAIL mve_matvec_tail_fixed', out.getvalue())

    def test_runners_file(self):
        path = self.tmp / 'runners.json'
        path.write_text(json.dumps([MATVEC]))
        argv = self.argv([MATVEC], clang=False)
        argv[0:2] = ['--runners-file', str(path)]
        self.assertEqual(self.main(argv)[0], 0)
        argv[1] = str(self.tmp / 'missing.json')
        self.assertEqual(self.main(argv)[0], 2)

    def test_rejects_empty_or_malformed_lists(self):
        bad = [[], {}, None, 'x', [None], [{}], [dict(MATVEC, extra=1)],
               [{k: v for k, v in MATVEC.items() if k != 'opts'}], [MATVEC, MATVEC], [dict(MATVEC, name='')],
               [dict(MATVEC, name='a/b')],
               [dict(MATVEC, script='../run_x.py')], [dict(MATVEC, script='fvp_ci_plan.py')],
               [dict(MATVEC, script='run_no_such_runner.py')], [dict(MATVEC, args='--datatype q7')],
               [dict(MATVEC, args=[''])], [dict(MATVEC, opts=[])], [dict(MATVEC, opts=['O4'])],
               [dict(MATVEC, opts=['-O2'])], [dict(MATVEC, compilers=[])], [dict(MATVEC, compilers=['icc'])],
               [dict(MATVEC, compilers=['gcc', 'gcc'])], [dict(MATVEC, control='--source x')],
               [dict(MATVEC, control=['@/etc/passwd'])], [dict(MATVEC, control=['@../x.c'])],
               [dict(MATVEC, control=[1])]]
        for runners in bad:
            with self.subTest(runners=runners):
                self.calls = []
                code, out = self.main(self.argv(runners))
                self.assertEqual(code, 2)
                self.assertEqual(self.calls, [])
                self.assertIn('::error::', out)
        for text in ('', 'not json', '{"name": 1}'):
            argv = self.argv([])
            argv[1] = text
            self.assertEqual(self.main(argv)[0], 2)

    def test_rejects_missing_tools_and_paths(self):
        cases = [(self.argv([SIN_COS], clang=False), 'atfe-clang'),
                 (self.argv([SIN_COS], upstream=False), 'upstream')]
        for name in ('core', 'dfp', 'fvp', 'clang', 'upstream'):
            argv = self.argv([SIN_COS])
            argv[argv.index(str(self.tmp / name))] = str(self.tmp / 'missing')
            cases.append((argv, 'missing'))
        argv = self.argv([SIN_COS])
        argv[argv.index(str(self.tmp / 'fvp'))] = str(self.tmp / 'dfp')
        cases.append((argv, 'no file'))
        for argv, message in cases:
            with self.subTest(message=message):
                self.calls = []
                code, out = self.main(argv)
                self.assertEqual((code, self.calls), (2, []))
                self.assertIn(message, out)

    def test_required_arguments(self):
        for drop in ('--runners', '--cmsis-core', '--cortex-dfp', '--fvp', '--build-root'):
            argv = self.argv([MATVEC], clang=False, upstream=False)
            i = argv.index(drop)
            del argv[i:i + 2]
            with self.subTest(drop=drop), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as raised:
                driver.main(argv)
            self.assertEqual(raised.exception.code, 2)

    def test_accepts_every_planned_runner(self):
        for shard in plan.shards(plan.RUNNERS, 4):
            runners = driver.validate(json.loads(shard['runners']))
            self.assertEqual(any('clang' in r['compilers'] for r in runners), shard['clang'])


if __name__ == '__main__':
    unittest.main()
