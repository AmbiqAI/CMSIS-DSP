import contextlib
import io
import os
import shutil
import subprocess
import unittest

import ci_plan
from test_inventory import HELPER, ORPHAN, TESTS, Tree


class Plan(Tree):
    def setUp(self):
        super().setUp()
        # A second suite, which reaches the orphan.
        self.write("Testing/desc.txt", open(self.root / "Testing/desc.txt").read().replace(
            "            suite Basic Benchmarks F32 {",
            "            suite Basic Tests Q31 {\n                class = BasicTestsQ31\n"
            "                folder = BasicMathsQ31\n                Functions {\n"
            "                    Test orphan:test_orphan_f32\n                }\n            }\n"
            "            suite Basic Benchmarks F32 {"))
        self.write("Testing/Source/Tests/BasicTestsQ31.cpp", TESTS.replace("BasicTestsF32", "BasicTestsQ31"))
        self.write("Testing/cmake/ci_suites.txt", "# enabled suites\nBasicTestsF32\nBasicTestsQ31  # second\n")
        self.git("init", "-q", "-b", "base")
        self.commit("base")
        self.git("checkout", "-q", "-b", "change")
        self.output = self.root / "github_output"

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=plan", "-c", "user.email=plan@example.invalid",
                        *args], check=True, capture_output=True)

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)

    def run_plan(self, *extra):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
            status = ci_plan.main(["--root", str(self.root), "--diff-base", "base", "--output", str(self.output),
                                   *extra])
        written = self.output.read_text() if self.output.exists() else ""
        return status, dict(line.split("=", 1) for line in written.splitlines()), errors.getvalue()

    def planned(self):
        status, result, errors = self.run_plan()
        self.assertEqual(status, 0, errors)
        return result

    def test_no_change_runs_no_target(self):
        self.commit("empty")
        self.assertEqual(self.planned(), {"host_suites": "BasicTestsF32;BasicTestsQ31", "target_suites": ""})

    def test_kernel_change_runs_the_suites_that_reach_it(self):
        self.write(HELPER, (self.root / HELPER).read_text() + "// changed\n")
        self.commit("helper")
        self.assertEqual(self.planned()["target_suites"], "BasicTestsF32")

    def test_kernel_only_one_suite_reaches(self):
        self.write(ORPHAN, (self.root / ORPHAN).read_text() + "\n")
        self.commit("orphan")
        self.assertEqual(self.planned()["target_suites"], "BasicTestsQ31")

    def test_change_outside_runs_no_target(self):
        self.write("README.md", "x\n")
        self.commit("readme")
        self.assertEqual(self.planned()["target_suites"], "")

    def test_header_runs_every_enabled_suite(self):
        self.write("Include/dsp/basic_math_functions.h", "// changed\n")
        self.commit("header")
        self.assertEqual(self.planned()["target_suites"], "BasicTestsF32;BasicTestsQ31")

    def test_deleted_kernel_runs_every_enabled_suite(self):
        os.remove(self.root / ORPHAN)
        self.commit("remove")
        self.assertEqual(self.planned()["target_suites"], "BasicTestsF32;BasicTestsQ31")

    def test_renamed_kernel_runs_every_enabled_suite(self):
        self.git("mv", ORPHAN, "Source/BasicMathFunctions/arm_moved_f32.c")
        self.commit("rename")
        self.assertEqual(self.planned()["target_suites"], "BasicTestsF32;BasicTestsQ31")

    def test_suites_outside_the_list_do_not_run(self):
        self.write("Testing/cmake/ci_suites.txt", "BasicTestsF32\n")
        self.commit("only F32")
        self.git("branch", "-f", "base", "HEAD")
        self.write(ORPHAN, (self.root / ORPHAN).read_text() + "// changed\n")
        self.commit("orphan")
        self.assertEqual(self.planned(), {"host_suites": "BasicTestsF32", "target_suites": ""})

    def test_order_follows_the_list(self):
        self.write("Testing/cmake/ci_suites.txt", "BasicTestsQ31\nBasicTestsF32\n")
        self.commit("order")
        self.assertEqual(self.planned()["host_suites"], "BasicTestsQ31;BasicTestsF32")

    def test_output_is_appended(self):
        self.output.write_text("earlier=1\n")
        self.commit("empty")
        self.assertEqual(self.planned()["earlier"], "1")

    def test_stdout_without_output(self):
        self.commit("empty")
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            status = ci_plan.main(["--root", str(self.root), "--diff-base", "base"])
        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "host_suites=BasicTestsF32;BasicTestsQ31\ntarget_suites=\n")

    def test_full_runs_every_listed_suite_on_the_targets(self):
        self.write(HELPER, (self.root / HELPER).read_text() + "// changed\n")
        self.commit("helper")
        status, result, errors = self.run_full()
        self.assertEqual(status, 0, errors)
        self.assertEqual(result, {"host_suites": "BasicTestsF32;BasicTestsQ31",
                                  "target_suites": "BasicTestsF32;BasicTestsQ31"})
        self.assertIn("full run", errors)

    def test_full_follows_the_list(self):
        self.write("Testing/cmake/ci_suites.txt", "BasicTestsQ31\n")
        status, result, _ = self.run_full()
        self.assertEqual((status, result), (0, {"host_suites": "BasicTestsQ31", "target_suites": "BasicTestsQ31"}))

    def test_full_needs_no_git(self):
        shutil.rmtree(self.root / ".git")
        status, result, errors = self.run_full()
        self.assertEqual(status, 0, errors)
        self.assertEqual(result["target_suites"], "BasicTestsF32;BasicTestsQ31")

    def test_full_still_checks_the_suites_file(self):
        self.write("Testing/cmake/ci_suites.txt", "NoSuchSuite\n")
        status, result, errors = self.run_full()
        self.assertEqual((status, result), (1, {}))
        self.assertIn("NoSuchSuite is not a suite", errors)

    def test_full_and_diff_base_are_exclusive(self):
        for argv in (["--root", str(self.root)],
                     ["--root", str(self.root), "--full", "--diff-base", "base"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                ci_plan.main(argv + ["--output", str(self.output)])
            self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.output.exists())

    def run_full(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
            status = ci_plan.main(["--root", str(self.root), "--full", "--output", str(self.output)])
        written = self.output.read_text() if self.output.exists() else ""
        return status, dict(line.split("=", 1) for line in written.splitlines()), errors.getvalue()

    def rejects(self, said, *extra):
        status, result, errors = self.run_plan(*extra)
        self.assertEqual(status, 1, errors)
        self.assertIn(said, errors)
        self.assertEqual(result, {})

    def test_bad_suites_files(self):
        for text, said in (("BasicTestsF32\nNoSuchSuite\n", "NoSuchSuite is not a suite"),
                           ("BasicBenchF32\n", "BasicBenchF32 is not a suite"),
                           ("BasicTestsF32\nBasicTestsF32\n", "listed twice"),
                           ("# nothing\n\n", "lists no suite")):
            with self.subTest(said=said):
                self.write("Testing/cmake/ci_suites.txt", text)
                self.rejects(said)
        self.rejects("cannot read", "--suites-file", str(self.root / "none.txt"))

    def test_unknown_base(self):
        self.rejects("git diff against no-such-ref failed", "--diff-base", "no-such-ref")

    def test_unwritable_output(self):
        status, _, errors = self.run_plan("--output", str(self.root / "no" / "dir" / "out"))
        self.assertEqual(status, 1)
        self.assertIn("cannot write", errors)


FILTERING_F16 = {
    "arm_biquad_cascade_df1_f16.c": "BIQUADF16",
    "arm_biquad_cascade_df1_init_f16.c": "BIQUADF16",
    "arm_biquad_cascade_df2T_f16.c": "BIQUADF16",
    "arm_biquad_cascade_df2T_init_f16.c": "BIQUADF16",
    "arm_biquad_cascade_stereo_df2T_f16.c": "BIQUADF16",
    "arm_biquad_cascade_stereo_df2T_init_f16.c": "BIQUADF16",
    "arm_fir_f16.c": "FIRF16",
    "arm_fir_init_f16.c": "FIRF16",
    "arm_correlate_f16.c": "MISCF16",
    "arm_levinson_durbin_f16.c": "MISCF16",
}

# The float16 kernels outside FilteringFunctions: the suite that tests each, by folder under Source. A changed
# kernel may run other float16 suites as well (arm_add_f16.c also runs StatsTestsF16).
FLOAT16 = {
    "BasicMathFunctions": {"BasicTestsF16": "abs add clip dot_prod mult negate offset scale sub"},
    "BayesFunctions": {"BayesF16": "gaussian_naive_bayes_predict"},
    "ComplexMathFunctions": {"ComplexTestsF16": "cmplx_conj cmplx_dot_prod cmplx_mag cmplx_mag_squared "
                                                "cmplx_mult_cmplx cmplx_mult_real"},
    "DistanceFunctions": {"DistanceTestsF16": "braycurtis_distance canberra_distance chebyshev_distance "
                                              "cityblock_distance correlation_distance cosine_distance "
                                              "euclidean_distance jensenshannon_distance minkowski_distance"},
    "FastMathFunctions": {"FastMathF16": "atan2 vexp vinverse vlog"},
    "InterpolationFunctions": {"InterpolationTestsF16": "bilinear_interp linear_interp"},
    "MatrixFunctions": {"BinaryExactF16": "mat_cmplx_mult",
                        "MatrixTrackGF16": "householder mat_add mat_cholesky mat_cmplx_trans mat_inverse mat_mult "
                                           "mat_qr mat_scale mat_solve_lower_triangular mat_solve_upper_triangular "
                                           "mat_sub mat_trans mat_vec_mult"},
    "SVMFunctions": {"SVMF16": "svm_linear_init svm_linear_predict svm_polynomial_init svm_polynomial_predict "
                               "svm_rbf_init svm_rbf_predict svm_sigmoid_init svm_sigmoid_predict"},
    "StatisticsFunctions": {"StatsTestsF16": "absmax absmax_no_idx absmin absmin_no_idx accumulate entropy "
                                             "kullback_leibler logsumexp_dot_prod logsumexp max max_no_idx mean "
                                             "min min_no_idx mse power rms std var"},
    "SupportFunctions": {"SupportBarTestsF16": "barycenter",
                         "SupportTestsF16": "copy fill weighted_average"},
    "TransformFunctions": {"MFCCF16": "mfcc mfcc_init",
                           "LegacyCFFTF16": "bitreversal cfft_radix2 cfft_radix2_init cfft_radix4_init",
                           "TransformCF16": "cfft cfft_init cfft_radix4",
                           "TransformRF16": "rfft_fast rfft_fast_init"},
}
FLOAT16_CONVERSIONS = ("arm_f16_to_f64.c", "arm_f16_to_float.c", "arm_f16_to_q15.c", "arm_f64_to_f16.c",
                       "arm_float_to_f16.c", "arm_q15_to_f16.c")
# The matrix initializer is passed to a helper instead of called. Deprecated public CFFT APIs are
# exercised by LegacyCFFT and LegacyCFFTF16.
# This standalone radix-8 helper has no in-tree caller; public f16 CFFTs use radix-4 kernels.
FLOAT16_UNREACHED = (
    "Source/MatrixFunctions/arm_mat_init_f16.c",
    "Source/TransformFunctions/arm_cfft_radix8_f16.c",
)
E02 = ("BasicTestsF16", "StatsTestsF16", "SupportTestsF16", "SupportBarTestsF16", "InterpolationTestsF16", "SVMF16",
       "BayesF16", "DistanceTestsF16", "TransformCF16", "TransformRF16")
# UnaryTestsF16 and BinaryTestsF16 fail on F and H at -O0; other suites test their kernels.
FLOAT16_SUITES_LEFT_OUT = ("BinaryTestsF16", "UnaryTestsF16")


def float16_kernels():
    """{kernel path: the suite that tests it} for FLOAT16 and FLOAT16_CONVERSIONS."""
    kernels = {f"Source/SupportFunctions/{name}": "SupportTestsF16" for name in FLOAT16_CONVERSIONS}
    for folder, suites in FLOAT16.items():
        for suite, names in suites.items():
            kernels.update({f"Source/{folder}/arm_{name}_f16.c": suite for name in names.split()})
    return kernels


class Shipped(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cls.inventory = ci_plan.Inventory(cls.root)
        cls.enabled = ci_plan.read_suites(os.path.join(cls.root, "Testing", "cmake", "ci_suites.txt"), cls.inventory)

    def test_suites_file_names_suites(self):
        self.assertTrue(self.enabled)

    def test_lms_kernels_run_their_suite(self):
        for kind in ("f32", "q15", "q31"):
            suite = "LMS" + kind.upper()
            for name in ("lms", "lms_init", "lms_norm", "lms_norm_init"):
                path = f"Source/FilteringFunctions/arm_{name}_{kind}.c"
                with self.subTest(path=path):
                    self.assertIn(suite, ci_plan.plan(self.inventory, self.enabled, [path])[0])

    def test_legacy_cfft_kernel_files_map_to_ci_suites(self):
        cases = {
            "arm_cfft_radix2_f32.c": ["LegacyCFFT"],
            "arm_cfft_radix4_f32.c": ["LegacyCFFT"],
            "arm_cfft_radix2_init_f32.c": ["LegacyCFFT"],
            "arm_cfft_radix4_init_f32.c": ["LegacyCFFT"],
            "arm_cfft_radix2_q15.c": ["LegacyCFFT"],
            "arm_cfft_radix4_q15.c": ["LegacyCFFT"],
            "arm_cfft_radix2_init_q15.c": ["LegacyCFFT"],
            "arm_cfft_radix4_init_q15.c": ["LegacyCFFT"],
            "arm_cfft_radix2_q31.c": ["LegacyCFFT"],
            "arm_cfft_radix4_q31.c": ["LegacyCFFT"],
            "arm_cfft_radix2_init_q31.c": ["LegacyCFFT"],
            "arm_cfft_radix4_init_q31.c": ["LegacyCFFT"],
            "arm_cfft_radix2_f16.c": ["LegacyCFFTF16"],
            "arm_cfft_radix4_f16.c": ["LegacyCFFTF16"],
            "arm_cfft_radix2_init_f16.c": ["LegacyCFFTF16"],
            "arm_cfft_radix4_init_f16.c": ["LegacyCFFTF16"],
            "arm_bitreversal_f16.c": ["LegacyCFFTF16"],
        }
        for kernel, suites in cases.items():
            path = f"Source/TransformFunctions/{kernel}"
            with self.subTest(kernel=kernel):
                targets, _ = ci_plan.plan(self.inventory, self.enabled, [path])
                self.assertTrue(set(suites).issubset(targets))
        targets, _ = ci_plan.plan(self.inventory, self.enabled,
                                  ["Source/TransformFunctions/arm_bitreversal.c"])
        self.assertIn("LegacyCFFT", targets)

    def test_legacy_cfft_patterns_map_to_their_suites(self):
        for path, suites in (
                ("Testing/Patterns/DSP/Transform/LegacyCFFT/Inputs1_f32.txt", ["LegacyCFFT", "LegacyCFFTF16"]),
                ("Testing/Patterns/DSP/Transform/LegacyCFFT/RefRadix4FwdRev_q31.txt", ["LegacyCFFT", "LegacyCFFTF16"]),
                ("Testing/Patterns/DSP/Transform/LegacyCFFT/Inputs1_f16.txt", ["LegacyCFFT", "LegacyCFFTF16"]),
                ("Testing/Patterns/DSP/Transform/LegacyCFFT/ExpectedRadix2Flag0_q15.txt", ["LegacyCFFT", "LegacyCFFTF16"]),
                ("Testing/Patterns/DSP/Transform/LegacyCFFT/ExpectedRadix2Flag0_q31.txt", ["LegacyCFFT", "LegacyCFFTF16"])):
            with self.subTest(path=path):
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], suites)

    def test_float16_filtering_kernels_run_their_suites(self):
        folder = "Source/FilteringFunctions"
        kernels = sorted(name for name in os.listdir(os.path.join(self.root, folder)) if name.endswith("_f16.c"))
        self.assertEqual(kernels, sorted(FILTERING_F16))
        for name, suite in FILTERING_F16.items():
            with self.subTest(kernel=name):
                targets, mapped = ci_plan.plan(self.inventory, self.enabled, [f"{folder}/{name}"])
                self.assertEqual(targets, [suite])
                self.assertEqual(mapped, {f"{folder}/{name}": [suite]})

    def test_float16_complex_magnitude_runs_its_suites(self):
        # ComplexTestsF16 calls the kernel in whole vectors and remainders; MFCCF16 reaches it through arm_mfcc_f16.
        targets, _ = ci_plan.plan(self.inventory, self.enabled, ["Source/ComplexMathFunctions/arm_cmplx_mag_f16.c"])
        self.assertIn("ComplexTestsF16", targets)
        self.assertIn("MFCCF16", targets)
        self.assertEqual(ci_plan.plan(self.inventory, self.enabled, ["Testing/Source/Tests/ComplexTestsF16.cpp"])[0],
                         ["ComplexTestsF16"])

    def test_mfcc_per_size_initializers_run_their_suites(self):
        for kind, suite in (("f32", "MFCCInitF32"), ("q31", "MFCCInitQ31"),
                            ("q15", "MFCCInitQ15"), ("f16", "MFCCInitF16")):
            with self.subTest(kind=kind):
                path = f"Source/TransformFunctions/arm_mfcc_init_{kind}.c"
                targets, mapped = ci_plan.plan(self.inventory, self.enabled, [path])
                self.assertIn(suite, targets)
                self.assertIn(suite, mapped[path])
                for changed in (f"Testing/Source/Tests/{suite}.cpp",
                                f"Testing/Include/Tests/{suite}.h",
                                f"Testing/Patterns/DSP/Transform/{suite}/Inputs1_{kind}.txt"):
                    self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [changed])[0], [suite])

    def test_float16_suite_sources_run_only_their_suite(self):
        for suite in sorted(set(FILTERING_F16.values())):
            for path in (f"Testing/Source/Tests/{suite}.cpp", f"Testing/Include/Tests/{suite}.h"):
                with self.subTest(path=path):
                    self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [suite])

    def test_float16_log_and_exp_kernels_run_the_fast_math_suites(self):
        # arm_mfcc_f16 takes the logarithm of its mel energies and the Helium naive Bayes that of its class
        # priors, so their suites run for arm_vlog_f16.c as well.
        for kernel, more in (("arm_vlog_f16.c", ["MFCCF16", "TransformBufferSizesF16", "BayesF16"]),
                             ("arm_vexp_f16.c", [])):
            with self.subTest(kernel=kernel):
                targets, _ = ci_plan.plan(self.inventory, self.enabled, [f"Source/FastMathFunctions/{kernel}"])
                self.assertEqual(targets, ["FastMathF16", "FastMathClassF16"] + more)
        for path in ("Testing/Source/Tests/FastMathClassF16.cpp", "Testing/Include/Tests/FastMathClassF16.h",
                     "Testing/Patterns/DSP/FastMath/FastMathClassF16/LogRefs1_f16.txt"):
            with self.subTest(path=path):
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], ["FastMathClassF16"])

    def test_kullback_leibler_kernels_run_the_stats_class_suites(self):
        for kind, suites in (("f16", ["StatsClassF16", "StatsTestsF16"]), ("f32", ["StatsTestsF32", "StatsClassF32"])):
            with self.subTest(kind=kind):
                path = f"Source/StatisticsFunctions/arm_kullback_leibler_{kind}.c"
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], suites)
        for suite, kind in (("StatsClassF16", "f16"), ("StatsClassF32", "f32")):
            for path in (f"Testing/Source/Tests/{suite}.cpp", f"Testing/Include/Tests/{suite}.h",
                         f"Testing/Patterns/DSP/Stats/{suite}/Refs1_{kind}.txt"):
                with self.subTest(path=path):
                    self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [suite])

    def test_change_outside_the_float16_kernels_runs_no_float16_suite(self):
        targets, _ = ci_plan.plan(self.inventory, self.enabled, ["Source/FilteringFunctions/arm_fir_f32.c"])
        self.assertTrue(targets)
        self.assertFalse(set(targets) & set(FILTERING_F16.values()))
        for kernel in ("BasicMathFunctions/arm_add_f32.c", "StatisticsFunctions/arm_mean_f32.c",
                       "SupportFunctions/arm_float_to_q15.c", "InterpolationFunctions/arm_linear_interp_f32.c",
                       "DistanceFunctions/arm_cosine_distance_f32.c", "MatrixFunctions/arm_mat_mult_f32.c",
                       "TransformFunctions/arm_cfft_f32.c", "TransformFunctions/arm_rfft_fast_f32.c"):
            with self.subTest(kernel=kernel):
                targets, _ = ci_plan.plan(self.inventory, self.enabled, [f"Source/{kernel}"])
                self.assertTrue(targets)
                self.assertEqual([name for name in targets if name.endswith("F16")], [])

    def test_remaining_float16_suites_are_enabled(self):
        self.assertLessEqual(set(E02), set(self.enabled))
        float16 = {name for name in self.inventory.suites if name.endswith("F16")}
        self.assertEqual(float16 - set(self.enabled), set(FLOAT16_SUITES_LEFT_OUT))

    def test_every_float16_kernel_runs_the_suite_that_tests_it(self):
        kernels = float16_kernels()
        named = sorted(path for path in self.inventory.kernels if "f16" in os.path.basename(path))
        filtering = [f"Source/FilteringFunctions/{name}" for name in FILTERING_F16]
        self.assertEqual(named, sorted([*kernels, *filtering, *FLOAT16_UNREACHED]))
        for path, suite in kernels.items():
            with self.subTest(kernel=path):
                targets, _ = ci_plan.plan(self.inventory, self.enabled, [path])
                self.assertIn(suite, targets)
                self.assertEqual([name for name in targets if not name.endswith("F16")], [])

    def test_float16_kernel_no_test_reaches_runs_no_suite(self):
        for path in FLOAT16_UNREACHED:
            with self.subTest(kernel=path):
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [])

    def test_float16_kernels_shared_by_several_suites(self):
        for kernel, suites in (
                ("BasicMathFunctions/arm_add_f16.c", ["BasicTestsF16", "StatsTestsF16"]),
                ("BasicMathFunctions/arm_dot_prod_f16.c", ["MatrixTrackGF16", "MFCCF16", "TransformBufferSizesF16",
                                                          "BasicTestsF16", "DistanceTestsF16"]),
                ("StatisticsFunctions/arm_max_f16.c", ["StatsTestsF16", "BayesF16"]),
                ("StatisticsFunctions/arm_mean_f16.c", ["StatsTestsF16", "DistanceTestsF16"]),
                ("SupportFunctions/arm_f16_to_q15.c", ["SupportExactF16", "SupportTestsF16"]),
                ("SupportFunctions/arm_fill_f16.c", ["SupportTestsF16", "SupportBarTestsF16"]),
                ("TransformFunctions/arm_cfft_f16.c", ["MFCCF16", "TransformBufferSizesF16", "TransformCF16",
                                                       "TransformRF16"]),
                ("TransformFunctions/arm_rfft_fast_f16.c", ["MFCCF16", "TransformBufferSizesF16", "TransformRF16"])):
            with self.subTest(kernel=kernel):
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [f"Source/{kernel}"])[0], suites)

    def test_remaining_float16_suite_sources_run_only_their_suite(self):
        for suite in E02:
            for path in (f"Testing/Source/Tests/{suite}.cpp", f"Testing/Include/Tests/{suite}.h"):
                with self.subTest(path=path):
                    self.assertTrue(os.path.isfile(os.path.join(self.root, path)))
                    self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [suite])

    def test_float16_patterns_run_the_suites_of_their_folder(self):
        for path, suites in (
                ("Testing/Patterns/DSP/BasicMaths/BasicMathsF16/Input1_f16.txt", ["BasicTestsF16"]),
                ("Testing/Patterns/DSP/Stats/StatsF16/Input1_f16.txt", ["StatsTestsF16"]),
                ("Testing/Patterns/DSP/Distance/DistanceF16/Dims1_s16.txt", ["DistanceTestsF16"]),
                ("Testing/Patterns/DSP/Matrix/Unary/UnaryF16/DimsInvert1_s16.txt", []),
                # The complex and the real transform read one folder.
                ("Testing/Patterns/DSP/Transform/TransformF16/ComplexInputSamples_Noisy_16_1_f16.txt",
                 ["TransformCF16", "TransformRF16"])):
            with self.subTest(path=path):
                self.assertTrue(os.path.isfile(os.path.join(self.root, path)))
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], suites)

    def test_exact_filter_kernels_run_their_exact_suites(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        inventory = ci_plan.Inventory(root)
        enabled = ci_plan.read_suites(os.path.join(root, "Testing", "cmake", "ci_suites.txt"), inventory)
        for kernel, suite in (("arm_biquad_cascade_df1_q31.c", "FilterExactQ31"),
                              ("arm_biquad_cascade_df1_q15.c", "FilterExactQ15")):
            targets, _ = ci_plan.plan(inventory, enabled, ["Source/FilteringFunctions/" + kernel])
            self.assertIn(suite, targets)
    def test_float_to_q_kernels_run_their_exact_suite(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        inventory = ci_plan.Inventory(root)
        enabled = ci_plan.read_suites(os.path.join(root, "Testing", "cmake", "ci_suites.txt"), inventory)
        for kernel in ("q7", "q15", "q31"):
            targets, _ = ci_plan.plan(inventory, enabled, [f"Source/SupportFunctions/arm_float_to_{kernel}.c"])
            self.assertEqual(targets, ["SupportExactF32"])

    def test_track_g_support_bayes_kernels_run_remainder_suite(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        inventory = ci_plan.Inventory(root)
        enabled = ci_plan.read_suites(os.path.join(root, "Testing", "cmake", "ci_suites.txt"), inventory)
        for path in ("Source/SupportFunctions/arm_copy_f32.c",
                     "Source/SupportFunctions/arm_fill_f32.c",
                     "Source/SupportFunctions/arm_float_to_f64.c",
                     "Source/SupportFunctions/arm_weighted_average_f32.c",
                     "Source/BayesFunctions/arm_gaussian_naive_bayes_predict_f32.c"):
            with self.subTest(path=path):
                targets, _ = ci_plan.plan(inventory, enabled, [path])
                self.assertIn("TrackGSupportBayesF32", targets)

    def test_sort_and_spline_kernels_run_a_ci_suite(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        inventory = ci_plan.Inventory(root)
        enabled = ci_plan.read_suites(os.path.join(root, "Testing", "cmake", "ci_suites.txt"), inventory)
        for kernel, suite in (("SupportFunctions/arm_sort_f32.c", "SortExactF32"),
                              ("SupportFunctions/arm_bitonic_sort_f32.c", "SortExactF32"),
                              ("SupportFunctions/arm_bubble_sort_f32.c", "SortExactF32"),
                              ("SupportFunctions/arm_selection_sort_f32.c", "SortExactF32"),
                              ("SupportFunctions/arm_merge_sort_f32.c", "SortExactF32"),
                              ("InterpolationFunctions/arm_spline_interp_f32.c", "InterpolationTestsF32")):
            targets, _ = ci_plan.plan(inventory, enabled, ["Source/" + kernel])
            self.assertEqual(targets, [suite], kernel)

    def test_chebyshev_kernels_run_the_exact_distance_suites(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        inventory = ci_plan.Inventory(root)
        enabled = ci_plan.read_suites(os.path.join(root, "Testing", "cmake", "ci_suites.txt"), inventory)
        for kind, suites in (("f32", ["DistanceTestsF32", "DistanceExactF32"]),
                             ("f64", ["DistanceTestsF64", "DistanceExactF32"]),
                             ("f16", ["DistanceTestsF16", "DistanceExactF16"])):
            path = f"Source/DistanceFunctions/arm_chebyshev_distance_{kind}.c"
            self.assertEqual(ci_plan.plan(inventory, enabled, [path])[0], suites, path)
        for kind in ("F32", "F16"):
            for path in (f"Testing/Source/Tests/DistanceExact{kind}.cpp", f"Testing/Include/Tests/DistanceExact{kind}.h",
                         f"Testing/Patterns/DSP/Distance/DistanceExact{kind}/Sizes1_u32.txt"):
                self.assertTrue(os.path.isfile(os.path.join(root, path)), path)
                self.assertEqual(ci_plan.plan(inventory, enabled, [path])[0], [f"DistanceExact{kind}"], path)

    def test_fast_and_opt_filter_kernels_run_their_suite(self):
        kernels = (
            "arm_biquad_cascade_df1_fast_q15.c", "arm_biquad_cascade_df1_fast_q31.c",
            "arm_conv_fast_q15.c", "arm_conv_fast_q31.c", "arm_conv_fast_opt_q15.c",
            "arm_conv_opt_q15.c", "arm_conv_opt_q7.c", "arm_correlate_fast_q15.c",
            "arm_correlate_fast_q31.c", "arm_correlate_fast_opt_q15.c", "arm_correlate_opt_q15.c",
            "arm_correlate_opt_q7.c", "arm_fir_fast_q15.c", "arm_fir_fast_q31.c",
            "arm_fir_decimate_fast_q15.c", "arm_fir_decimate_fast_q31.c",
        )
        for kernel in kernels:
            path = "Source/FilteringFunctions/" + kernel
            with self.subTest(kernel=kernel):
                targets, _ = ci_plan.plan(self.inventory, self.enabled, [path])
                self.assertEqual(targets, ["FilterFastOpt"])
        for path in ("Testing/Source/Tests/FilterFastOpt.cpp", "Testing/Include/Tests/FilterFastOpt.h"):
            self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], ["FilterFastOpt"])

    def test_sparse_fir_kernels_run_the_sparse_suite(self):
        for kind in ("f32", "q31", "q15", "q7"):
            for name in (f"arm_fir_sparse_{kind}.c", f"arm_fir_sparse_init_{kind}.c"):
                path = f"Source/FilteringFunctions/{name}"
                with self.subTest(path=path):
                    self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], ["SparseFIR"])

    def test_complex_matrix_products_run_a_ci_suite(self):
        # BinaryTestsF16 is not enabled, so the float16 kernel runs the exact suite alone.
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        inventory = ci_plan.Inventory(root)
        enabled = ci_plan.read_suites(os.path.join(root, "Testing", "cmake", "ci_suites.txt"), inventory)
        for kind, suite in (("f32", "BinaryTestsF32"), ("f16", "BinaryExactF16"), ("q31", "BinaryTestsQ31"),
                            ("q15", "BinaryTestsQ15")):
            targets, _ = ci_plan.plan(inventory, enabled, [f"Source/MatrixFunctions/arm_mat_cmplx_mult_{kind}.c"])
            self.assertEqual(targets, [suite], kind)
        for path in ("Testing/Source/Tests/BinaryExactF16.cpp", "Testing/Include/Tests/BinaryExactF16.h",
                     "Testing/Patterns/DSP/Matrix/Binary/BinaryExactF16/Refs1_f16.txt"):
            self.assertEqual(ci_plan.plan(inventory, enabled, [path])[0], ["BinaryExactF16"], path)

    def test_controller_sin_cos_kernels_run_their_suites(self):
        for kind in ("f32", "q31"):
            suite = f"ControllerSinCos{kind.upper()}"
            for path in (f"Source/ControllerFunctions/arm_sin_cos_{kind}.c",
                         f"Testing/Source/Tests/{suite}.cpp", f"Testing/Include/Tests/{suite}.h",
                         f"Testing/Patterns/DSP/Controller/{suite}/Inputs1_{kind}.txt",
                         f"Testing/Patterns/DSP/Controller/{suite}/Refs1_f64.txt"):
                with self.subTest(path=path):
                    self.assertTrue(os.path.isfile(os.path.join(self.root, path)), path)
                    self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [suite])
        path = "Testing/Patterns/DSP/Controller/ControllerSinCosQ31/Exact1_q31.txt"
        self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], ["ControllerSinCosQ31"])

    def test_svm_kernels_run_their_exact_suites(self):
        # SVMF32 is not enabled, so the float32 kernels run the exact suite alone.
        for kernel in ("linear", "polynomial", "rbf", "sigmoid"):
            for step in ("init", "predict"):
                for kind, suites in (("f32", ["SVMExactF32"]), ("f16", ["SVMExactF16", "SVMF16"])):
                    path = f"Source/SVMFunctions/arm_svm_{kernel}_{step}_{kind}.c"
                    self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], suites, path)
        for kind in ("F32", "F16"):
            for path in (f"Testing/Source/Tests/SVMExact{kind}.cpp", f"Testing/Include/Tests/SVMExact{kind}.h",
                         f"Testing/Patterns/DSP/SVM/SVMExact{kind}/RefsSigmoid1_s32.txt",
                         f"Testing/Patterns/DSP/SVM/SVMExact{kind}/InputsLinear1_{kind.lower()}.txt"):
                self.assertTrue(os.path.isfile(os.path.join(self.root, path)), path)
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [f"SVMExact{kind}"], path)

    def test_fixed_rfft_initialisers_run_their_suites(self):
        # TransformBufferSizes calls some of the initialisers too, so it may run alongside.
        for kind in ("Q15", "Q31"):
            suite = f"TransformRFFTFixed{kind}"
            for n in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
                path = f"Source/TransformFunctions/RFFTFixedTables/arm_rfft_init_{n}_{kind.lower()}.c"
                self.assertTrue(os.path.isfile(os.path.join(self.root, path)), path)
                self.assertIn(suite, ci_plan.plan(self.inventory, self.enabled, [path])[0], path)
            for path in (f"Testing/Source/Tests/{suite}.cpp", f"Testing/Include/Tests/{suite}.h",
                         f"Testing/Patterns/DSP/Transform/{suite}/InitRefs1_s32.txt",
                         f"Testing/Patterns/DSP/Transform/{suite}/Inputs1_{kind.lower()}.txt"):
                self.assertTrue(os.path.isfile(os.path.join(self.root, path)), path)
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [suite], path)

    def test_pid_kernels_run_the_controller_suites(self):
        for kind in ("F32", "Q31", "Q15"):
            for step in ("init", "reset"):
                path = f"Source/ControllerFunctions/arm_pid_{step}_{kind.lower()}.c"
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [f"ControllerPID{kind}"], path)
            for path in (f"Testing/Source/Tests/ControllerPID{kind}.cpp", f"Testing/Include/Tests/ControllerPID{kind}.h",
                         f"Testing/Patterns/DSP/Controller/ControllerPID{kind}/Refs1_{kind.lower()}.txt"):
                self.assertTrue(os.path.isfile(os.path.join(self.root, path)), path)
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [f"ControllerPID{kind}"], path)


    def test_clarke_park_header_runs_its_suites(self):
        # The transforms are inline in the header, which every suite includes: each suite calls its four.
        targets, _ = ci_plan.plan(self.inventory, self.enabled, ["Include/dsp/controller_functions.h"])
        for kind in ("F32", "Q31"):
            suite = f"ControllerClarkePark{kind}"
            self.assertIn(suite, targets)
            self.assertEqual(sorted(self.inventory.suites[suite].calls),
                             [f"arm_{name}_{kind.lower()}" for name in ("clarke", "inv_clarke", "inv_park", "park")])
            for path in (f"Testing/Source/Tests/{suite}.cpp", f"Testing/Include/Tests/{suite}.h",
                         f"Testing/Patterns/DSP/Controller/{suite}/Pairs1_{kind.lower()}.txt",
                         f"Testing/Patterns/DSP/Controller/{suite}/ParkRefs1_{'f64' if kind == 'F32' else 'q31'}.txt"):
                self.assertTrue(os.path.isfile(os.path.join(self.root, path)), path)
                self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], [suite], path)

    def test_lattice_filter_kernels_run_their_suite(self):
        for kind in ("f32", "q15", "q31"):
            for family in ("fir", "iir"):
                for function in (f"arm_{family}_lattice_{kind}", f"arm_{family}_lattice_init_{kind}"):
                    path = f"Source/FilteringFunctions/{function}.c"
                    self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0],
                                     ["LatticeFilters"], path)
        for path in ("Testing/Source/Tests/LatticeFilters.cpp",
                     "Testing/Include/Tests/LatticeFilters.h",
                     "Testing/Patterns/DSP/Filtering/LatticeFilters/RefsFir1_q15.txt"):
            self.assertTrue(os.path.isfile(os.path.join(self.root, path)), path)
            self.assertEqual(ci_plan.plan(self.inventory, self.enabled, [path])[0], ["LatticeFilters"], path)


if __name__ == "__main__":
    unittest.main()
