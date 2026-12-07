"""The CMSIS-DSP host reference (Testing/hct/host_reference): what it builds and every configuration it refuses.

    python -m unittest discover -s Testing/hct/host_reference -p "test_*.py" -v

With HCT_ROOT set to a helia-core-tester checkout, the manifest is also read with hct's own reader; with
HCT_REQUIRED=1 that check must run.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[2]
MANIFEST = "cmsis_dsp_host_reference.json"
GENERATOR = ["-G", "Ninja"] if shutil.which("ninja") else []
REFUSAL = "CMSIS-DSP host reference:"
X86 = platform.machine().lower() in ("x86_64", "amd64", "i386", "i686")
# a*b + c fused, as the Cortex-M targets' VFMA does, in scalar code as theirs; x86 needs -mfma for it.
FP_OPTIONS = ["-O2", "-fno-fast-math", "-ffp-contract=fast", "-fno-tree-vectorize", "-fno-tree-slp-vectorize",
              *(["-mfma"] if X86 else [])]
# GCC only: generic x86-64 tuning in GCC 13 and later leaves a loop-carried sum += a*b unfused.
GCC_OPTIONS = ["--param=avoid-fma-max-bits=0"]
OFF_OPTIONS = ["HELIUM", "HELIUMEXPERIMENTAL", "MVEF", "MVEI", "MVEFLOAT16", "NEON", "NEONEXPERIMENTAL",
               "AUTOVECTORIZE", "LOOPUNROLL", "DISABLEFLOAT16", "ARMAC5", "FASTBUILD", "ROUNDING", "MATRIXCHECK"]
# The option pinning float16 evaluation, and what 2048 + (1055/1024)(994/1024) = 2049 + 94 * 2^-20 gives with it,
# by float16_t: 2050 when rounded to half once (a fused half FMA), 2048 when first rounded to float (2049, a tie).
F16_OPTION = "-fexcess-precision=standard"
F16_PRODUCT_SUM = {"__fp16": 2050, "_Float16": 2048}
# The kernels whose Helium paths the helium-order build stands for (HOST_REFERENCE_HELIUM_ORDER_KERNELS).
FIXED_FFT_KERNELS = ["arm_cfft_q15", "arm_cfft_q31", "arm_rfft_q15", "arm_rfft_q31"]
HELIUM_ORDER_KERNELS = ["arm_cmplx_mult_cmplx_f32", "arm_mat_cmplx_mult_f32", "arm_mat_vec_mult_f32",
                        "arm_biquad_cascade_df1_f32",
                        *FIXED_FFT_KERNELS]
PATH_MACROS = ["ARM_MATH_DSP", "ARM_MATH_MVEI", "ARM_MATH_MVEF", "ARM_MATH_HELIUM", "ARM_MATH_MVE_FLOAT16",
               "ARM_MATH_AUTOVECTORIZE", "ARM_MATH_NEON", "ARM_MATH_NEON_EXPERIMENTAL", "ARM_MATH_NEON_FLOAT16",
               "ARM_MATH_LOOPUNROLL", "ARM_MATH_ROUNDING", "ARM_MATH_MATRIX_CHECK", "__ARM_FEATURE_DSP",
               "__ARM_FEATURE_MVE"]


def configure(build, *args, env=None, generator=None):
    return subprocess.run(["cmake", "-S", str(PROJECT), "-B", str(build), *(generator or GENERATOR), *args],
                          text=True, capture_output=True, check=False,
                          env=None if env is None else {**os.environ, **env})


def launcher(directory, *flags):
    """A compiler launcher that appends `flags` to every compile, past any flag CMake scans."""
    script = Path(directory) / "append-flags.sh"
    script.write_text('#!/bin/sh\nexec "$@" ' + " ".join(flags) + "\n")
    script.chmod(0o755)
    return script


def run(*cmd):
    return subprocess.run([str(c) for c in cmd], text=True, capture_output=True, check=False)


def smoke(manifest, executable, *definitions):
    """Builds smoke.c from what the manifest says alone and runs it."""
    flags = [f"-D{d}" for d in manifest["compile_definitions"]] + list(definitions)
    flags.append(f"-DHOST_REFERENCE_F16_PRODUCT_SUM={F16_PRODUCT_SUM[manifest['float16_type']]}")
    for directory in manifest["include_dirs"]:
        flags += ["-I", directory]
    compiled = run(manifest["c_compiler"]["path"], *flags, *manifest["library_compile_options"], PROJECT / "smoke.c",
                   manifest["archive"], *[f"-l{lib}" for lib in manifest["link_libraries"]], "-o", executable)
    if compiled.returncode != 0:
        raise AssertionError(compiled.stderr)
    return run(executable)


def accepts(flag):
    """True when the host C compiler compiles a trivial file with `flag`."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "empty.c"
        source.write_text("int main(void) { return 0; }\n")
        return run(os.environ.get("CC", "cc"), flag, "-c", source, "-o", Path(tmp) / "empty.o").returncode == 0


class HostReferenceBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.build_dir = Path(cls._tmp.name) / "host-ref"
        cls.configured = configure(cls.build_dir, "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
        cls.built = (run("cmake", "--build", cls.build_dir, "--parallel", os.cpu_count() or 4)
                     if cls.configured.returncode == 0 else None)
        cls.manifest = (json.loads((cls.build_dir / MANIFEST).read_text())
                        if cls.built is not None and cls.built.returncode == 0 else None)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.configured.returncode, 0, self.configured.stdout + self.configured.stderr)
        self.assertEqual(self.built.returncode, 0, self.built.stdout[-4000:] + self.built.stderr[-4000:])

    def test_manifest(self):
        manifest = self.manifest
        self.assertEqual(manifest["reference_definitions"], {})
        self.assertEqual(manifest["schema"], "hct/host-reference/1")
        self.assertEqual(manifest["library"], "cmsis-dsp")
        self.assertEqual(Path(manifest["source_dir"]), ROOT)
        self.assertTrue(Path(manifest["archive"]).is_file())
        self.assertEqual([Path(d).resolve() for d in manifest["include_dirs"]],
                         [ROOT / "Include", ROOT / "dsppp" / "Include"])
        gcc = GCC_OPTIONS if manifest["c_compiler"]["id"] == "GNU" else []
        self.assertEqual(manifest["library_compile_options"], FP_OPTIONS + gcc + [F16_OPTION])
        self.assertEqual(manifest["link_libraries"], ["m"])
        self.assertTrue(Path(manifest["c_compiler"]["path"]).is_file())
        self.assertIn(manifest["c_compiler"]["id"], ("GNU", "Clang", "AppleClang"))
        definitions = manifest["compile_definitions"]
        self.assertIn("__GNUC_PYTHON__", definitions)
        # float16_t is the compiler's __fp16 where Arm's header defines it, otherwise _Float16 through two
        # definitions every caller needs too.
        if manifest["float16_type"] == "__fp16":
            self.assertEqual(definitions, ["__GNUC_PYTHON__"])
        else:
            self.assertEqual(manifest["float16_type"], "_Float16")
            self.assertEqual(sorted(definitions), ["ARM_FLOAT16_SUPPORTED=", "__GNUC_PYTHON__", "float16_t=_Float16"])

    def test_every_source_compiles_as_the_plain_c_reference(self):
        commands = json.loads((self.build_dir / "compile_commands.json").read_text())
        sources = [c for c in commands if "/Source/" in c["file"].replace("\\", "/")]
        self.assertGreater(len(sources), 600)
        for command in sources:
            with self.subTest(file=command["file"]):
                text = command["command"]
                for option in self.manifest["library_compile_options"]:
                    self.assertIn(option, text)
                for forbidden in ("-Ofast", "-ffast-math", "-ffp-contract=off", "ARM_MATH_LOOPUNROLL", "ARM_MATH_HELIUM", "ARM_MATH_MVE",
                                  "ARM_MATH_NEON", "ARM_MATH_AUTOVECTORIZE", "DISABLEFLOAT16", "ARM_MATH_ROUNDING",
                                  "ARM_MATH_MATRIX_CHECK"):
                    self.assertNotIn(forbidden, text)
        self.assertTrue(any(c["file"].endswith("host_reference_guard.c") for c in commands))

    def test_the_archive_holds_every_family_and_the_f16_kernels(self):
        symbols = run("nm", self.manifest["archive"]).stdout
        # The type and name are the last two fields, whatever nm prints before them (address, member name).
        defined = {line.split()[-1].lstrip("_") for line in symbols.splitlines()
                   if len(line.split()) >= 2 and line.split()[-2] in ("T", "S", "R", "D")}
        for name in ("arm_add_f32", "arm_add_f16", "arm_add_q15", "arm_mat_mult_f32", "arm_fir_f32",
                     "arm_rfft_fast_f32", "cmsis_dsp_host_reference"):
            self.assertIn(name, defined)
        # Declared only for the MVE build, so its absence shows no MVE path was compiled.
        self.assertNotIn("arm_biquad_cascade_df1_mve_init_f32", defined)
        # Only the helium-order build keeps a kernel under a second name.
        self.assertEqual([s for s in defined if s.endswith("_source_order")], [])
        self.assertGreater(len([s for s in defined if s.startswith("arm_")]), 700)

    def test_a_caller_built_from_the_manifest_alone_gets_exact_results(self):
        result = smoke(self.manifest, self.build_dir / "smoke")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS: 0 failure(s)", result.stdout)

    def test_a_caller_that_expects_the_helium_order_is_told_apart(self):
        result = smoke(self.manifest, self.build_dir / "smoke-helium", "-DHOST_REFERENCE_ORDER_HELIUM")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        failed = {line for line in result.stdout.splitlines() if line.startswith("FAIL: arm_")}
        exact = {"FAIL: arm_mat_cmplx_mult_f32 sums in helium order", "FAIL: arm_mat_vec_mult_f32 sums in helium order",
                 *(f"FAIL: {kernel} halves as Helium does" for kernel in FIXED_FFT_KERNELS)}
        # The plain C complex multiply leaves the fused product to the compiler: GCC fuses the one Helium
        # rounds, Clang the one Helium fuses, so its check fails with GCC only.
        self.assertLessEqual(exact, failed)
        self.assertLessEqual(failed, exact | {"FAIL: arm_cmplx_mult_cmplx_f32 rounds as Helium does"})

    def test_hct_reads_the_manifest(self):
        hct = os.environ.get("HCT_ROOT")
        if not hct:
            if os.environ.get("HCT_REQUIRED") == "1":
                self.fail("HCT_REQUIRED=1 but HCT_ROOT is not set")
            self.skipTest("HCT_ROOT is not set")
        code = ("import sys; from helia_core_tester.core.host_reference import load_manifest; "
                "r = load_manifest(sys.argv[1], library='cmsis-dsp'); print(r.library, r.float16_type)")
        result = subprocess.run(["uv", "run", "--frozen", "--project", hct, "python", "-c", code,
                                 str(self.build_dir / MANIFEST)], cwd=hct, text=True, capture_output=True,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"cmsis-dsp {self.manifest['float16_type']}", result.stdout)


class HeliumOrderBuildTest(unittest.TestCase):
    """The build the cortex-m55 goldens are recorded from: CMSISDSP_HOST_REFERENCE_ORDER=helium."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.build_dir = Path(cls._tmp.name) / "host-ref-helium"
        cls.configured = configure(cls.build_dir, "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                                   "-DCMSISDSP_HOST_REFERENCE_ORDER=helium")
        cls.built = (run("cmake", "--build", cls.build_dir, "--parallel", os.cpu_count() or 4)
                     if cls.configured.returncode == 0 else None)
        cls.manifest = (json.loads((cls.build_dir / MANIFEST).read_text())
                        if cls.built is not None and cls.built.returncode == 0 else None)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.configured.returncode, 0, self.configured.stdout + self.configured.stderr)
        self.assertEqual(self.built.returncode, 0, self.built.stdout[-4000:] + self.built.stderr[-4000:])

    def test_the_manifest_names_the_definition_it_took(self):
        # helia-core-tester refuses a variant build whose manifest does not repeat its definitions.
        self.assertEqual(self.manifest["reference_definitions"], {"CMSISDSP_HOST_REFERENCE_ORDER": "helium"})
        gcc = GCC_OPTIONS if self.manifest["c_compiler"]["id"] == "GNU" else []
        self.assertEqual(self.manifest["library_compile_options"], FP_OPTIONS + gcc + [F16_OPTION])
        self.assertIn("float sums in helium order", self.configured.stdout)

    def test_every_replaced_kernel_is_in_the_archive_once_under_each_name(self):
        symbols = run("nm", self.manifest["archive"]).stdout
        defined = [line.split()[-1].lstrip("_") for line in symbols.splitlines()
                   if len(line.split()) >= 2 and line.split()[-2] == "T"]
        for kernel in HELIUM_ORDER_KERNELS:
            self.assertEqual(defined.count(kernel), 1, kernel)
            self.assertEqual(defined.count(kernel + "_source_order"), 1, kernel)
        self.assertEqual(sorted(s for s in defined if s.endswith("_source_order")),
                         sorted(k + "_source_order" for k in HELIUM_ORDER_KERNELS))

    def test_only_the_replaced_kernels_are_built_otherwise(self):
        commands = json.loads((self.build_dir / "compile_commands.json").read_text())
        renamed, helium = {}, {}
        for command in commands:
            path = Path(command["file"])
            if "_source_order" in command["command"]:
                renamed[path.stem] = command["command"]
            if path.parent.name == "helium_order":
                helium[path.stem] = command["command"]
        self.assertEqual(sorted(renamed), sorted(HELIUM_ORDER_KERNELS))
        self.assertEqual(sorted(helium), sorted(HELIUM_ORDER_KERNELS))
        for kernel in HELIUM_ORDER_KERNELS:
            self.assertIn(f"-D{kernel}={kernel}_source_order", renamed[kernel])
            self.assertIn("/Source/", renamed[kernel])
            self.assertIn("-DCMSISDSP_HOST_REFERENCE_ORDER_HELIUM", helium[kernel])
            for option in self.manifest["library_compile_options"]:
                self.assertIn(option, helium[kernel])
            for forbidden in ("-Ofast", "-ffast-math", "-ffp-contract=off"):
                self.assertNotIn(forbidden, helium[kernel])
        # A helium-order source outside this build would define its kernel a second time.
        for kernel in HELIUM_ORDER_KERNELS:
            with tempfile.TemporaryDirectory() as tmp:
                alone = run(self.manifest["c_compiler"]["path"], "-I", ROOT / "Include", "-c",
                            PROJECT / "helium_order" / f"{kernel}.c", "-o", Path(tmp) / "alone.o")
            self.assertNotEqual(alone.returncode, 0, kernel)
            self.assertIn("helium-order host reference only", alone.stderr)

    def test_a_caller_gets_the_helium_order(self):
        result = smoke(self.manifest, self.build_dir / "smoke", "-DHOST_REFERENCE_ORDER_HELIUM")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS: 0 failure(s)", result.stdout)

    def test_a_caller_that_expects_the_source_order_is_told_apart(self):
        result = smoke(self.manifest, self.build_dir / "smoke-source")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(sorted(line for line in result.stdout.splitlines() if line.startswith("FAIL: arm_")),
                         sorted([*(f"FAIL: {kernel} halves as plain C does" for kernel in FIXED_FFT_KERNELS),
                                 "FAIL: arm_mat_cmplx_mult_f32 fuses each product in source order",
                                 "FAIL: arm_mat_vec_mult_f32 sums in source order"]))


class HostReferenceRefusalTest(unittest.TestCase):
    """Each configuration that would change the reference fails the configure, naming the cause."""

    def refuses(self, args, message, env=None, generator=None):
        # A fresh directory each time: a cached CMAKE_C_FLAGS would carry into the next configure.
        with tempfile.TemporaryDirectory() as tmp:
            result = configure(Path(tmp) / "build", *args, env=env, generator=generator)
        output = result.stdout + result.stderr
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn(REFUSAL, output)
        self.assertIn(message, " ".join(output.split()))

    def test_every_helium_order_kernel_is_tested(self):
        text = (PROJECT / "CMakeLists.txt").read_text()
        listed = re.search(r"set\(HOST_REFERENCE_HELIUM_ORDER_KERNELS([^)]*)\)", text).group(1).split()
        self.assertEqual(sorted(Path(k).name for k in listed), sorted(HELIUM_ORDER_KERNELS))

    def test_an_order_it_does_not_build(self):
        for order in ("neon", "Helium", "", "source;helium"):
            with self.subTest(order=order):
                self.refuses([f"-DCMSISDSP_HOST_REFERENCE_ORDER={order}"],
                             "CMSISDSP_HOST_REFERENCE_ORDER names no order this project builds (source or helium)")

    def test_every_refused_option_is_tested(self):
        text = (PROJECT / "CMakeLists.txt").read_text()
        listed = re.search(r"set\(HOST_REFERENCE_OFF_OPTIONS([^)]*)\)", text).group(1).split()
        self.assertEqual(sorted(listed), sorted(OFF_OPTIONS))

    def test_a_code_path_option(self):
        for option in OFF_OPTIONS:
            with self.subTest(option=option):
                self.refuses([f"-D{option}=ON"], f"{option}=ON changes what the reference computes or builds")

    def test_turning_the_reference_off(self):
        self.refuses(["-DCMSISDSP_HOST_REFERENCE=OFF"], "this project only builds the host reference")

    def test_unsafe_floating_point_flags(self):
        for flag in ("-ffast-math", "-Ofast", "-funsafe-math-optimizations",
                     "-fassociative-math", "-freciprocal-math", "-ffinite-math-only", "-fno-signed-zeros",
                     "-fno-honor-nans", "-fno-honor-infinities", "-fexcess-precision=fast", "-fcx-limited-range",
                     "-fcx-fortran-rules", "-fapprox-func", "-ffp-model=fast", "-ffp-model=aggressive", "-mrecip",
                     "-mrecip=all", "-mfpmath=387", "-mfpmath=sse+387", "-fsingle-precision-constant",
                     "-ffp-eval-method=double", "-ffp-eval-method=extended"):
            with self.subTest(flag=flag):
                if accepts(flag):
                    self.refuses([f"-DCMAKE_C_FLAGS={flag}"], f"CMAKE_C_FLAGS contains '{flag}'")
                else:
                    # A flag this compiler rejects already fails CMake's compiler check.
                    with tempfile.TemporaryDirectory() as tmp:
                        self.assertNotEqual(configure(Path(tmp) / "build", f"-DCMAKE_C_FLAGS={flag}").returncode, 0)
        self.refuses(["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_FLAGS_RELEASE=-O3 -ffast-math"],
                     "CMAKE_C_FLAGS_RELEASE contains '-ffast-math'")

    def test_contraction_is_not_an_unsafe_flag(self):
        text = (PROJECT / "CMakeLists.txt").read_text()
        unsafe = re.search(r'set\(HOST_REFERENCE_UNSAFE_FP\s+"([^"]*)"', text).group(1)
        self.assertNotIn("fp-contract", unsafe)
        # Every other unsafe flag still is; the build's own -ffp-contract=fast comes after CMAKE_C_FLAGS.
        result = configure(Path(self._tmp()) / "build", "-DCMAKE_C_FLAGS=-ffp-contract=off")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def _tmp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def test_a_build_that_does_not_fuse(self):
        # Appended past the build's own -ffp-contract=fast, so only the probe can see it.
        with tempfile.TemporaryDirectory() as tmp:
            self.refuses([f"-DCMAKE_C_COMPILER_LAUNCHER={launcher(tmp, '-ffp-contract=off')}"],
                         "a*b + c is not fused into one rounding")

    def test_a_gcc_build_that_avoids_fma_chains(self):
        # What GCC 13+ does for generic x86-64: a loop-carried sum += a*b left unfused. The probe's dot product
        # must see it; elsewhere the parameter changes nothing and the configure passes.
        compiler = os.environ.get("CC", "cc")
        version = run(compiler, "--version").stdout
        if "Free Software Foundation" not in version or not X86:
            self.skipTest("only GCC on x86 avoids FMA chains")
        with tempfile.TemporaryDirectory() as tmp:
            self.refuses([f"-DCMAKE_C_COMPILER_LAUNCHER={launcher(tmp, '--param=avoid-fma-max-bits=128')}"],
                         "a*b + c is not fused into one rounding")

    @unittest.skipUnless(X86, "only x86 needs -mfma to fuse")
    def test_an_x86_build_without_fma(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.refuses([f"-DCMAKE_C_COMPILER_LAUNCHER={launcher(tmp, '-mno-fma')}"],
                         "a*b + c is not fused into one rounding")

    def test_an_unsafe_flag_in_cc(self):
        compiler = os.environ.get("CC", "cc")
        self.refuses([], "CMAKE_C_COMPILER_ARG1 contains '-ffast-math'", env={"CC": f"{compiler} -ffast-math"})

    def test_float16_evaluated_otherwise_than_pinned(self):
        # A flag added past every scan (here by a launcher) still meets the probe: with _Float16 as float the
        # product is kept in float on every host.
        with tempfile.TemporaryDirectory() as tmp:
            self.refuses([f"-DCMAKE_C_COMPILER_LAUNCHER={launcher(tmp, '-D_Float16=float')}"],
                         "is not evaluated")

    @unittest.skipUnless(platform.machine() in ("x86_64", "AMD64"), "x87 exists only on x86")
    def test_x87_intermediates(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "x87.c"
            probe.write_text("int main(void) { volatile float x = 1.0f, y = 5.9604644775390625e-08f; "
                             "float d = (x + y) - x; return d != 0.0f; }\n")
            built = run(os.environ.get("CC", "cc"), "-O2", "-mfpmath=387", probe, "-o", Path(tmp) / "x87")
            if built.returncode != 0 or run(Path(tmp) / "x87").returncode == 0:
                self.skipTest("this compiler does not evaluate float in x87 precision with -mfpmath=387")
            self.refuses([f"-DCMAKE_C_COMPILER_LAUNCHER={launcher(tmp, '-mfpmath=387')}"],
                         "float intermediates are not rounded to float")

    @unittest.skipUnless(shutil.which("ninja"), "needs Ninja for a multi-config generator")
    def test_a_multi_config_generator(self):
        self.refuses([], "needs a single-configuration generator", generator=["-G", "Ninja Multi-Config"])

    def test_flags_that_do_not_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.refuses([f"-DCMAKE_C_COMPILER_LAUNCHER={launcher(tmp, '-fno-such-flag-for-the-reference')}"],
                         "does not compile an empty program")

    def test_every_path_macro_is_tested(self):
        text = (PROJECT / "CMakeLists.txt").read_text()
        listed = re.search(r"set\(HOST_REFERENCE_PATH_MACROS([^)]*)\)", text).group(1).split()
        self.assertEqual(sorted(listed), sorted(PATH_MACROS))

    def test_a_path_macro_in_the_flags(self):
        for macro in ("ARM_MATH_MVEI", "ARM_MATH_HELIUM", "ARM_MATH_LOOPUNROLL", "ARM_MATH_NEON", "__ARM_FEATURE_DSP",
                      "ARM_MATH_ROUNDING", "ARM_MATH_MATRIX_CHECK"):
            with self.subTest(macro=macro):
                self.refuses([f"-DCMAKE_C_FLAGS=-D{macro}=1"],
                             f"the compile flags select a code path or change results ({macro}")

    def test_programs_that_do_not_run_on_this_host(self):
        # As a cross compiler's would not: the linker launcher replaces each linked program with one that fails.
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "foreign-link.sh"
            script.write_text('#!/bin/sh\n"$@" || exit $?\nout=; prev=\nfor a in "$@"; do [ "$prev" = -o ] && out=$a; '
                              'prev=$a; done\n[ -n "$out" ] && printf \'#!/bin/sh\\nexit 126\\n\' > "$out" && '
                              'chmod +x "$out"\nexit 0\n')
            script.chmod(0o755)
            self.refuses([f"-DCMAKE_C_LINKER_LAUNCHER={script}"], "does not run on this host")

    def test_a_cross_build(self):
        self.refuses(["-DCMAKE_SYSTEM_NAME=Generic", "-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY"],
                     "it is built for the host CPU")


class GuardTest(unittest.TestCase):
    """The guard compiled into the archive catches what reaches the target past the configure probes."""

    def compile(self, *definitions):
        with tempfile.TemporaryDirectory() as tmp:
            native = run(os.environ.get("CC", "cc"), "-D__GNUC_PYTHON__", "-I", ROOT / "Include",
                         "-c", PROJECT / "host_reference_guard.c", "-o", Path(tmp) / "guard.o", *definitions)
            if native.returncode != 0 and "needs float16_t" in native.stderr:
                native = run(os.environ.get("CC", "cc"), "-D__GNUC_PYTHON__", "-Dfloat16_t=_Float16",
                             "-DARM_FLOAT16_SUPPORTED=", "-I", ROOT / "Include", "-c",
                             PROJECT / "host_reference_guard.c", "-o", Path(tmp) / "guard.o", *definitions)
            return native

    def test_the_plain_build_passes(self):
        result = self.compile()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_path_macro_fails(self):
        for macro in PATH_MACROS:
            with self.subTest(macro=macro):
                result = self.compile(f"-D{macro}=1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("plain C code only", result.stderr)

    def test_no_float16_fails(self):
        result = run(os.environ.get("CC", "cc"), "-D__GNUC_PYTHON__", "-DDISABLEFLOAT16", "-I", ROOT / "Include",
                     "-fsyntax-only", PROJECT / "host_reference_guard.c")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("needs float16_t", result.stderr)


if __name__ == "__main__":
    sys.exit(unittest.main())
