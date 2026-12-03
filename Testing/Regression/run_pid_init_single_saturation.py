#!/usr/bin/env python3
# Copyright (c) 2026 Ambiq Micro, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Corstone-300 PID initialization regression.

The reference saturates once after evaluating each complete coefficient in
unbounded Python integers. The two D1 examples expose premature saturation
in A0 and A1; D2 exercises negation of the minimum. --source substitutes an
upstream arm_pid_init_q31.c and succeeds only if the first D1 is detected.
"""
import argparse
import itertools
import os
import random
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUILDS = (("dsp", "cortex-m55+nomve", False),
          ("dsp-be", "cortex-m55+nomve", True),
          ("plain", "cortex-m55+nomve+nodsp", False))
RANDOM_CASES = 512
SEED = 300


def saturate(value, bits):
    return max(-(1 << (bits - 1)), min((1 << (bits - 1)) - 1, value))


def model(kp, ki, kd, bits):
    return saturate(kp + ki + kd, bits), saturate(-kp - 2 * kd, bits), kd


def directed_cases(bits):
    scale = 1 << (bits - 1)
    lo, hi = -scale, scale - 1
    three_quarters = 3 * scale // 4
    # -0.9 is not exactly representable; quantize toward zero.
    return ([("D1", three_quarters, three_quarters, -three_quarters),
             ("D1", -(9 * scale // 10), 0, three_quarters),
             ("D2", 0, 0, -scale // 2)]
            + [("extrema", *gains) for gains in itertools.product((hi, lo), repeat=3)])


def cases(bits):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    edges = (lo, lo + 1, -(1 << (bits - 2)), -1, 0, 1,
             1 << (bits - 2), hi - 1, hi)
    rng = random.Random(SEED + bits)
    # The first D1 must remain first for the upstream negative control.
    gains = [row[1:] for row in directed_cases(bits)]
    gains += list(itertools.product(edges, repeat=3))
    gains += [tuple(rng.randint(lo, hi) for _ in range(3)) for _ in range(RANDOM_CASES)]
    return [(kp, ki, kd, *model(kp, ki, kd, bits)) for kp, ki, kd in gains]


def header(rows31, rows15):
    def array(name, rows):
        body = "\n".join("    {" + ", ".join(str(v) if v != -2147483648
                                                 else "(-2147483647 - 1)" for v in row) + "},"
                         for row in rows)
        return f"static const pid_case_t {name}[] = {{\n{body}\n}};\n"
    labels = ", ".join(f'"{row[0]}"' for row in directed_cases(32))
    return (f"static const char *const PID_DIRECTED_LABELS[] = {{{labels}}};\n"
            + array("Q31_CASES", rows31) + array("Q15_CASES", rows15))


def accepted(log, returncode, image, count, control):
    if returncode:
        return False
    lines = [line.strip() for line in log.splitlines()]
    if control:
        return (not any(line.startswith("PASS:") for line in lines)
                and any(re.fullmatch(r"FAIL: q31 D1 flag=0 A0 case=0 .+", line) for line in lines))
    return (not any(line.startswith("FAIL:") for line in lines)
            and lines.count(f"PASS: {count} PID initialization cases ({image})") == 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmsis-core", type=Path, required=True)
    parser.add_argument("--cortex-dfp", type=Path, required=True)
    parser.add_argument("--platform-linker", type=Path,
                        default=REPO / "Testing/cmake/target/corstone300_tests.ld")
    fvp = parser.add_mutually_exclusive_group(required=True)
    fvp.add_argument("--fvp-root", type=Path)
    fvp.add_argument("--fvp", type=Path)
    parser.add_argument("--compiler", default="arm-none-eabi-gcc")
    parser.add_argument("--linker", default="arm-none-eabi-gcc")
    parser.add_argument("--opt", choices=("O0", "O1", "O2", "O3"), default="O3")
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="upstream arm_pid_init_q31.c negative control")
    args = parser.parse_args(argv)
    if args.source and (args.source.name != "arm_pid_init_q31.c" or not args.source.is_file()):
        parser.error("--source must name an existing arm_pid_init_q31.c")

    q31 = args.source.resolve() if args.source else REPO / "Source/ControllerFunctions/arm_pid_init_q31.c"
    sources = (q31, REPO / "Source/ControllerFunctions/arm_pid_init_q15.c",
               HERE / "pid_init_single_saturation.c", HERE / "corstone300_console.c")
    rows31, rows15 = cases(32), cases(16)
    count = 2 * (len(rows31) + len(rows15))
    device = args.cortex_dfp.resolve() / "Device/ARMCM55"
    env = os.environ.copy()
    if args.fvp_root:
        root = args.fvp_root.resolve()
        env["LD_LIBRARY_PATH"] = ":".join([str(root / p) for p in
                                           ("python/lib", "fmtplib", "models/Linux64_GCC-9.3")]
                                          + [env.get("LD_LIBRARY_PATH", "")])
        executable = root / "models/Linux64_GCC-9.3/FVP_Corstone_SSE-300_Ethos-U55"
    else:
        executable = args.fvp.resolve()
    failed = False
    for image, cpu, big_endian in BUILDS:
        build = args.build_dir.resolve() / image
        build.mkdir(parents=True, exist_ok=True)
        (build / "pid_init_cases.h").write_text(header(rows31, rows15))
        flags = [f"-mcpu={cpu}", "-mthumb", "-mfloat-abi=hard", f"-{args.opt}",
                 "-ffunction-sections", "-fdata-sections", "-DARMCM55",
                 f'-DPID_IMAGE="{image}"', f"-DPID_EXPECT_DSP={int(image != 'plain')}"]
        if big_endian:
            flags.append("-DARM_MATH_BIG_ENDIAN")
        if "clang" in Path(args.compiler).name:
            flags.insert(0, "--target=arm-none-eabihf")
        for include in (build, REPO / "Include", REPO / "PrivateInclude",
                        args.cmsis_core / "Include", device / "Include"):
            flags.append("-I" + str(include.resolve()))
        objects = []
        for source in sources:
            obj = build / (source.stem + ".o")
            subprocess.run([args.compiler, *flags, "-c", str(source), "-o", str(obj)], check=True)
            objects.append(str(obj))
        elf = build / "pid_init_single_saturation.elf"
        subprocess.run([args.linker, f"-mcpu={cpu}", "-mthumb", "-mfloat-abi=hard", *objects,
                        str(device / "Source/startup_ARMCM55.c"), str(device / "Source/system_ARMCM55.c"),
                        "-DARMCM55", "-I" + str(args.cmsis_core.resolve() / "Include"),
                        "-I" + str(device / "Include"), "-L" + str(args.platform_linker.resolve().parent),
                        "-T" + str(args.platform_linker.resolve()), "--specs=nosys.specs",
                        "-Wl,--gc-sections", "-lm", "-o", str(elf)], check=True)
        cmd = [str(executable), "-a", str(elf)]
        for setting in ("mps3_board.visualisation.disable-visualisation=1",
                        "mps3_board.uart0.out_file=-", "mps3_board.uart0.unbuffered_output=1",
                        "mps3_board.uart0.shutdown_on_eot=1", "mps3_board.uart0.shutdown_tag=EXITTHESIM"):
            cmd += ["-C", setting]
        for port in (0, 1, 2, 5):
            cmd += ["-C", f"mps3_board.telnetterminal{port}.start_telnet=0"]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        (build / "run.log").write_text(log)
        print(log, end="" if log.endswith("\n") else "\n")
        if not accepted(log, result.returncode, image, count, bool(args.source)):
            print(f"FAIL: {image} did not produce the expected result")
            failed = True
        elif args.source:
            print(f"negative control detected q31 D1 ({image})")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
