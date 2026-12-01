import os
import shutil
import subprocess
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "list_variant_suites.cmake")
VARIANTS = "ABCIDEFGH"
M4 = "Cortex-M4 has no __fp16"
NO_F16 = {"D": M4, "E": M4, "I": "variant I builds with DISABLEFLOAT16"}
HOST_COMPILER = "the host compiler has no __fp16"
E17 = ["BIQUADF16", "FIRF16", "MISCF16"]
E02 = ["BasicTestsF16", "StatsTestsF16", "SupportTestsF16", "SupportBarTestsF16", "InterpolationTestsF16", "SVMF16",
       "BayesF16", "DistanceTestsF16", "TransformCF16", "TransformRF16"]


def ci_suites():
    with open(os.path.join(HERE, "ci_suites.txt")) as source:
        names = [line.split("#", 1)[0].strip() for line in source]
    return [name for name in names if name]


def list_suites(suites, *options):
    """(exit status, {variant: {suite: "run" or the reason it is skipped}}, stderr) of one run of the script."""
    cmake = os.environ.get("CMAKE_COMMAND") or shutil.which("cmake")
    if not cmake:
        raise AssertionError("no cmake: set CMAKE_COMMAND or put cmake on PATH")
    result = subprocess.run([cmake, "-DSUITES=" + ";".join(suites), *options, "-P", SCRIPT],
                            capture_output=True, text=True)
    table = {}
    for line in result.stderr.splitlines():
        words = line.split(" ", 2)
        if len(words) == 3 and words[1] == "run":
            table.setdefault(words[0], {})[words[2]] = "run"
        elif len(words) == 3 and words[1] == "skip":
            suite, reason = words[2].split(": ", 1)
            table.setdefault(words[0], {})[suite] = reason
    return result.returncode, table, result.stderr


class Variants(unittest.TestCase):
    def listed(self, suites, *options):
        status, table, errors = list_suites(suites, "-DSKIP_UNSUPPORTED=ON", *options)
        self.assertEqual(status, 0, errors)
        return table

    def test_ci_list_per_variant(self):
        suites = ci_suites()
        float16 = [name for name in suites if name.endswith("F16")]
        self.assertLessEqual(set(E17 + E02), set(float16))
        # The CI's hosts are x86-64, where GCC has no __fp16; an Arm host has it.
        for options, without in ((["-DHOST_FLOAT16=OFF"], {**NO_F16, **{variant: HOST_COMPILER for variant in "ABC"}}),
                                 ([], NO_F16)):
            with self.subTest(options=options):
                expected = {variant: {name: without[variant] if variant in without and name in float16 else "run"
                                      for name in suites} for variant in VARIANTS}
                self.assertEqual(self.listed(suites, *options), expected)

    def test_float16_suite_runs_only_with_float16(self):
        table = self.listed(["BasicTestsF32", "BIQUADF16"])
        self.assertEqual(sorted(table), sorted(VARIANTS))
        self.assertEqual({variant: suites["BIQUADF16"] for variant, suites in table.items()},
                         {**{variant: "run" for variant in "ABCFGH"}, **NO_F16})
        self.assertEqual({suites["BasicTestsF32"] for suites in table.values()}, {"run"})

    def test_remaining_float16_suites_run_only_with_float16(self):
        table = self.listed(E02)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                self.assertEqual(table[variant], {name: NO_F16.get(variant, "run") for name in E02})

    def test_host_compiler_without_float16(self):
        table = self.listed(["BasicTestsF32", "BIQUADF16"], "-DHOST_FLOAT16=OFF")
        self.assertEqual({variant: suites["BIQUADF16"] for variant, suites in table.items()},
                         {**{variant: "run" for variant in "FGH"}, **{variant: HOST_COMPILER for variant in "ABC"},
                          **NO_F16})
        self.assertEqual({suites["BasicTestsF32"] for suites in table.values()}, {"run"})

    def test_requested_float16_suite_is_refused_without_float16(self):
        for variant, reason, options in [(variant, NO_F16[variant], []) for variant in NO_F16] + \
                [(variant, HOST_COMPILER, ["-DHOST_FLOAT16=OFF"]) for variant in "ABC"]:
            for skip in ([], ["-DSKIP_UNSUPPORTED=OFF"]):
                with self.subTest(variant=variant, skip=skip):
                    status, table, errors = list_suites(["BasicTestsF32", "BIQUADF16"], f"-DVARIANT={variant}",
                                                        *options, *skip)
                    self.assertNotEqual(status, 0)
                    self.assertIn(f"Suite BIQUADF16 needs float16: {reason}", errors)
                    self.assertEqual(table, {})

    def test_requested_suites_run_where_supported(self):
        for variant in VARIANTS:
            suites = ["BasicTestsF32"] + (["BIQUADF16"] if variant in "ABCFGH" else [])
            with self.subTest(variant=variant):
                status, table, errors = list_suites(suites, f"-DVARIANT={variant}")
                self.assertEqual(status, 0, errors)
                self.assertEqual(table, {variant: {name: "run" for name in suites}})

    def test_bad_requests(self):
        for options, said in ((["-DVARIANT=Z"], "Unknown variant 'Z'"), ([], "names no suite")):
            with self.subTest(said=said):
                status, table, errors = list_suites([] if not options else ["BasicTestsF32"], *options)
                self.assertNotEqual(status, 0)
                self.assertIn(said, errors)
                self.assertEqual(table, {})

    def test_build_uses_the_same_selection(self):
        with open(os.path.join(HERE, "CMakeLists.txt")) as source:
            text = source.read()
        self.assertIn("include(${CMAKE_CURRENT_LIST_DIR}/variants.cmake)", text)
        self.assertRegex(text, r"dsp_test_select_suites\(\$\{CMSISDSP_TEST_VARIANT\} \"\$\{CMSISDSP_TEST_SUITES\}\"\s+"
                               r"\$\{CMSISDSP_TEST_SKIP_UNSUPPORTED\}")
        self.assertNotIn("set(variant_", text)


if __name__ == "__main__":
    unittest.main()
