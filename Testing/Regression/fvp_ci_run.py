#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run one shard of the Corstone-300 FVP regressions that fvp_ci_plan.py planned.

Each runner builds with every compiler at every optimization level, then runs its negative control against the
upstream worktree, where a control argument's leading '@' becomes that worktree's path. A failure does not stop
the shard. Exits 1 if any build or control failed and 2 if the runner list or the paths are unusable.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
KEYS = {'name', 'script', 'args', 'opts', 'compilers', 'control'}
NAME = re.compile(r'[A-Za-z0-9_.-]+')
SCRIPT = re.compile(r'run_[A-Za-z0-9_]+\.py')
OPT = re.compile(r'default|O[0-3]')
COMPILERS = ('gcc', 'clang')


class Invalid(Exception):
    pass


def strings(value, what, empty=True):
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise Invalid(f'{what} is not a list of non-empty strings')
    if not empty and not value:
        raise Invalid(f'{what} is empty')
    return value


def validate(runners):
    if not isinstance(runners, list) or not runners:
        raise Invalid('the runner list is empty or not a list')
    seen = set()
    for r in runners:
        if not isinstance(r, dict) or set(r) != KEYS:
            raise Invalid(f'runner entry must have exactly the keys {sorted(KEYS)}: {r!r}')
        name = r['name']
        if not isinstance(name, str) or not NAME.fullmatch(name) or name in seen:
            raise Invalid(f'runner name is invalid or repeated: {name!r}')
        seen.add(name)
        if not isinstance(r['script'], str) or not SCRIPT.fullmatch(r['script']):
            raise Invalid(f'{name}: script is not a run_*.py file name: {r["script"]!r}')
        if not (HERE / r['script']).is_file():
            raise Invalid(f'{name}: no script Testing/Regression/{r["script"]}')
        strings(r['args'], f'{name}: args')
        for opt in strings(r['opts'], f'{name}: opts', empty=False):
            if not OPT.fullmatch(opt):
                raise Invalid(f'{name}: unknown opt {opt!r}')
        compilers = strings(r['compilers'], f'{name}: compilers', empty=False)
        if not set(compilers) <= set(COMPILERS) or len(set(compilers)) != len(compilers):
            raise Invalid(f'{name}: compilers must be distinct names from {COMPILERS}: {compilers}')
        if r['control'] is not None:
            for a in strings(r['control'], f'{name}: control'):
                if a.startswith('@') and (a.startswith('@/') or '..' in Path(a[1:]).parts):
                    raise Invalid(f'{name}: control path leaves the upstream worktree: {a!r}')
    return runners


def load(args):
    try:
        text = args.runners_file.read_text() if args.runners_file else args.runners
        return validate(json.loads(text))
    except (OSError, ValueError) as e:
        raise Invalid(f'cannot read the runner list: {e}') from None


def build_commands(runner, common, clang, build_root):
    script = str(HERE / runner['script'])
    commands = []
    for compiler in runner['compilers']:
        for opt in runner['opts']:
            tool = ['--compiler', 'arm-none-eabi-gcc']
            if compiler == 'clang':
                tool = ['--compiler', str(clang), '--linker', 'arm-none-eabi-gcc']
            level = [] if opt == 'default' else ['--opt', opt]
            build_dir = build_root / runner['name'] / f'{compiler}-{opt}'
            commands.append((f'{compiler} {opt}', [sys.executable, script] + common + runner['args'] + tool + level
                             + ['--build-dir', str(build_dir)]))
    return commands


def control_command(runner, common, upstream, build_root):
    if not runner['control']:
        return None
    prefix = str(upstream).rstrip('/') + '/'
    control = [prefix + a[1:] if a.startswith('@') else a for a in runner['control']]
    return ('control', [sys.executable, str(HERE / runner['script'])] + common + runner['args'] + control
            + ['--build-dir', str(build_root / runner['name'] / 'control')])


def run(command):
    try:
        return subprocess.run(command, cwd=REPO).returncode == 0
    except OSError as e:
        print(f'cannot run {command[1]}: {e}', flush=True)
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--runners-file', type=Path, help='JSON list of runner entries')
    source.add_argument('--runners', help='JSON list of runner entries')
    parser.add_argument('--cmsis-core', type=Path, required=True)
    parser.add_argument('--cortex-dfp', type=Path, required=True)
    parser.add_argument('--fvp', type=Path, required=True)
    parser.add_argument('--atfe-clang', type=Path, help='ATfE clang, needed by a runner that builds with clang')
    parser.add_argument('--upstream', type=Path, help='Worktree of the upstream base, needed by a control')
    parser.add_argument('--build-root', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        runners = load(args)
        if any('clang' in r['compilers'] for r in runners) and args.atfe_clang is None:
            raise Invalid('a runner builds with clang and --atfe-clang is not given')
        if any(r['control'] for r in runners) and args.upstream is None:
            raise Invalid('a runner has a negative control and --upstream is not given')
        for path, kind in ((args.cmsis_core, 'dir'), (args.cortex_dfp, 'dir'), (args.fvp, 'file'),
                           (args.atfe_clang, 'file'), (args.upstream, 'dir')):
            if path is not None and not (path.is_dir() if kind == 'dir' else path.is_file()):
                raise Invalid(f'no {kind} {path}')
    except Invalid as e:
        print(f'::error::{e}', flush=True)
        return 2
    common = ['--cmsis-core', str(args.cmsis_core.resolve()), '--cortex-dfp', str(args.cortex_dfp.resolve()),
              '--fvp', str(args.fvp.resolve())]
    clang = args.atfe_clang.resolve() if args.atfe_clang else None
    upstream = args.upstream.resolve() if args.upstream else None
    build_root = args.build_root.resolve()
    results = []
    for r in runners:
        print(f'::group::{r["name"]}', flush=True)
        steps = build_commands(r, common, clang, build_root)
        control = control_command(r, common, upstream, build_root)
        if control:
            steps.append(control)
        failed = [label for label, command in steps if not run(command)]
        print('::endgroup::', flush=True)
        results.append((r['name'], [label for label, _ in steps], failed))
    for name, labels, failed in results:
        if failed:
            print(f'::error::FAIL {name}: {", ".join(failed)} (of {", ".join(labels)})', flush=True)
        else:
            print(f'PASS {name}: {", ".join(labels)}', flush=True)
    bad = sum(1 for _, _, failed in results if failed)
    print(f'{len(results) - bad} of {len(results)} runners passed', flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
