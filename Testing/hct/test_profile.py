"""Testing/hct/hct-library.yaml against the headers and files it names.

    python -m unittest discover -s Testing/hct -p "test_*.py" -v

Needs PyYAML. helia-core-tester checks the profile's form (`contract validate`); these tests check what only
this repository can: that its status codes are arm_status and that its paths exist.
"""

import json
import os
import re
import unittest
from itertools import product

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.path.join(HERE, "hct-library.yaml")

ENUM = re.compile(r"typedef\s+enum\s*\{(?P<body>[^}]*)\}\s*(?P<name>[A-Za-z_]\w*)\s*;", re.S)
MEMBER = re.compile(r"([A-Za-z_]\w*)\s*=\s*(-?\s*\d+)")


def _unique_mapping(loader, node, deep=False):
    keys = [loader.construct_object(key, deep=deep) for key, _ in node.value]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise yaml.constructor.ConstructorError(None, None, f"duplicate keys {duplicates}", node.start_mark)
    return loader.construct_mapping(node, deep=deep)


class _UniqueLoader(yaml.SafeLoader):
    pass


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_profile(path=PROFILE):
    with open(path, encoding="utf-8") as handle:
        return yaml.load(handle, Loader=_UniqueLoader)


def header_enum(text, name):
    """The members of `typedef enum {...} name;` by value; every member must have an explicit value."""
    found = [m for m in ENUM.finditer(text) if m.group("name") == name]
    if len(found) != 1:
        raise ValueError(f"{len(found)} definitions of enum {name}")
    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", found[0].group("body"), flags=re.S)
    entries = [entry.strip() for entry in body.split(",") if entry.strip()]
    members = {}
    for entry in entries:
        match = MEMBER.fullmatch(entry)
        if match is None:
            raise ValueError(f"enum {name}: member {entry!r} is not NAME = <decimal integer>")
        if match.group(1) in members:
            raise ValueError(f"enum {name}: {match.group(1)} appears twice")
        members[match.group(1)] = int(match.group(2).replace(" ", ""))
    return members


class HeaderEnumTest(unittest.TestCase):
    def test_reads_members_and_comments(self):
        text = "typedef enum\n{\n  A = 0, /**< ok, fine */\n  B = -1 // no\n} st;\n"
        self.assertEqual(header_enum(text, "st"), {"A": 0, "B": -1})

    def test_refuses_an_implicit_value(self):
        with self.assertRaisesRegex(ValueError, "is not NAME = <decimal integer>"):
            header_enum("typedef enum { A = 0, B } st;", "st")

    def test_refuses_a_value_it_would_read_only_in_part(self):
        for value in ("-1 + 1", "0x10", "1u", "(1)", "1 << 2"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "is not NAME = <decimal integer>"):
                header_enum(f"typedef enum {{ A = {value} }} st;", "st")

    def test_refuses_a_missing_or_repeated_enum(self):
        with self.assertRaisesRegex(ValueError, "0 definitions"):
            header_enum("typedef enum { A = 0 } other;", "st")
        with self.assertRaisesRegex(ValueError, "2 definitions"):
            header_enum("typedef enum { A = 0 } st;\ntypedef enum { A = 0 } st;", "st")

    def test_refuses_a_repeated_member(self):
        with self.assertRaisesRegex(ValueError, "appears twice"):
            header_enum("typedef enum { A = 0, A = 1 } st;", "st")

    def test_profile_loader_refuses_duplicate_keys(self):
        with self.assertRaisesRegex(yaml.constructor.ConstructorError, "duplicate keys"):
            yaml.load("a: 1\na: 2\n", Loader=_UniqueLoader)


class ProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile()
        cls.root = os.path.normpath(os.path.join(HERE, cls.profile["source_root"]))

    def test_source_root_is_this_checkout(self):
        self.assertTrue(os.path.isfile(os.path.join(self.root, "Include", "arm_math.h")), self.root)

    def test_status_codes_are_arm_status(self):
        status = self.profile["harness"]["status"]
        with open(os.path.join(self.root, "Include", "arm_math_types.h"), encoding="utf-8") as handle:
            header = header_enum(handle.read(), status["type"])
        self.assertEqual(status["codes"], header)
        self.assertEqual(header[status["success"]], 0)
        self.assertEqual(status["argument_error"], "ARM_MATH_ARGUMENT_ERROR")
        self.assertIn(status["argument_error"], header)

    def test_harness_headers_declare_every_exported_function(self):
        include_dir = os.path.join(self.root, "Include")
        quoted = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
        for key in ("includes", "header_includes"):
            seen, pending = set(), list(self.profile["harness"][key])
            while pending:
                name = os.path.normpath(pending.pop())
                path = os.path.join(include_dir, name)
                if name in seen or not os.path.isfile(path):
                    continue
                seen.add(name)
                with open(path, encoding="utf-8") as handle:
                    pending.extend(quoted.findall(handle.read()))
            with open(os.path.join(HERE, self.profile["contracts"]["signatures"]), encoding="utf-8") as handle:
                functions = json.load(handle)["functions"]
            missing = sorted({f["header"] for f in functions} - {"Include/" + name for name in seen})
            self.assertEqual(missing, [], key)

    def test_harness_headers_exist(self):
        harness = self.profile["harness"]
        for name in harness["includes"] + harness["header_includes"]:
            self.assertTrue(os.path.isfile(os.path.join(self.root, "Include", name)), name)

    def test_contracts_exist(self):
        self.assertTrue(os.path.isfile(os.path.join(HERE, self.profile["contracts"]["signatures"])))

    def test_host_reference_names_its_project_option_and_manifest(self):
        reference = self.profile["host_reference"]
        project = os.path.join(self.root, reference["project"])
        with open(os.path.join(project, "CMakeLists.txt"), encoding="utf-8") as handle:
            cmake = handle.read()
        self.assertRegex(cmake, rf"option\({re.escape(reference['option'])}\b")
        self.assertIn(f"/{reference['manifest']}\"", cmake)
        for relpath in reference["build_inputs"]:
            self.assertTrue(os.path.isdir(os.path.join(self.root, relpath)), relpath)

    def test_build_inputs_hold_every_file_the_host_reference_build_includes(self):
        # hct reuses a cached host-reference build until a build input changes, so a CMake file the
        # build includes from outside them would go stale unseen.
        inputs = [os.path.join(self.root, relpath) for relpath in self.profile["host_reference"]["build_inputs"]]
        include = re.compile(r"include\(\s*\$\{CMAKE_CURRENT_LIST_DIR\}/([^)\s]+)\s*\)")
        found = 0
        for directory, _, names in os.walk(os.path.join(self.root, "Source")):
            for name in names:
                if name != "CMakeLists.txt" and not name.endswith(".cmake"):
                    continue
                with open(os.path.join(directory, name), encoding="utf-8") as handle:
                    for relpath in include.findall(handle.read()):
                        target = os.path.normpath(os.path.join(directory, relpath))
                        found += 1
                        self.assertTrue(any(os.path.commonpath([target, root]) == root for root in inputs), target)
        self.assertGreater(found, 0)

    def test_the_helium_cpus_record_from_the_helium_order_reference(self):
        # A CPU built with Helium sums a few float kernels in lane order; its goldens come from the host
        # reference built in that order, and every other CPU's from the plain one.
        variants = self.profile["host_reference"]["variants"]
        self.assertEqual(variants, {"helium_order": {"definitions": {"CMSISDSP_HOST_REFERENCE_ORDER": "helium"},
                                                     "cpus": ["cortex-m55"]}})
        helium_cpus = sorted(cpu for cpu, values in self.profile["build"]["cpu_definitions"].items()
                             if values.get("HELIUM") == "ON")
        self.assertEqual(sorted(variants["helium_order"]["cpus"]), helium_cpus)
        project = os.path.join(self.root, self.profile["host_reference"]["project"])
        with open(os.path.join(project, "CMakeLists.txt"), encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn('CMSISDSP_HOST_REFERENCE_ORDER MATCHES "^(source|helium)$"', text)
        self.assertIn('\\"reference_definitions\\": {${reference_definitions}}', text)
        kernels = re.search(r"set\(HOST_REFERENCE_HELIUM_ORDER_KERNELS\s+([^)]*)\)", text).group(1).split()
        self.assertEqual(len(kernels), 3)
        for kernel in kernels:
            self.assertTrue(os.path.isfile(os.path.join(self.root, "Source", kernel + ".c")), kernel)
            self.assertTrue(os.path.isfile(os.path.join(project, "helium_order", os.path.basename(kernel) + ".c")),
                            kernel)
        self.assertEqual(sorted(os.listdir(os.path.join(project, "helium_order"))),
                         sorted(os.path.basename(kernel) + ".c" for kernel in kernels))

    def test_build_names_a_target_and_options_of_this_checkout(self):
        build = self.profile["build"]
        project = os.path.join(self.root, build.get("project", "."))
        self.assertTrue(os.path.isfile(os.path.join(project, "CMakeLists.txt")))
        with open(os.path.join(self.root, "Source", "CMakeLists.txt"), encoding="utf-8") as handle:
            source = handle.read()
        self.assertRegex(source, rf"add_library\({re.escape(build['target'])}\s")
        options = set(re.findall(r"^option\((\w+)", source, re.M))
        names = list(build.get("definitions", {}))
        for values in build.get("cpu_definitions", {}).values():
            names.extend(values)
        for name in names:
            if name == "CMSISCORE":
                self.assertIn("${CMSISCORE}/Include", source)
                continue
            self.assertIn(name, options, f"{name} is not an option of Source/CMakeLists.txt")

    def test_the_fvp_library_keeps_float_sums_in_source_order(self):
        # The recorded goldens sum in source order; hct builds the library with -Ofast, which would let the
        # compiler reassociate. Only the hct project adds the option: the shipped Source/ build does not.
        project = os.path.join(self.root, self.profile["build"].get("project", "."))
        self.assertEqual(os.path.normpath(project), os.path.join(HERE, "target"))
        with open(os.path.join(project, "CMakeLists.txt"), encoding="utf-8") as handle:
            text = re.sub(r"#[^\n]*", "", handle.read())
        self.assertRegex(text, r'add_subdirectory\("\$\{CMAKE_CURRENT_LIST_DIR\}/\.\./\.\./\.\./Source"')
        self.assertRegex(text, r"target_compile_options\(CMSISDSP\s+PRIVATE\s+-fno-associative-math\)")
        self.assertIn("FATAL_ERROR", text)
        for relpath in ("CMakeLists.txt", os.path.join("Source", "CMakeLists.txt"),
                        os.path.join("Source", "configDsp.cmake")):
            with open(os.path.join(self.root, relpath), encoding="utf-8") as handle:
                self.assertNotIn("associative-math", handle.read(), relpath)

    def test_pack_names_its_modules_and_descriptors(self):
        pack = self.profile["pack"]
        root = os.path.join(HERE, pack.get("path", "."))
        self.assertTrue(os.path.isdir(os.path.join(root, pack["descriptors"])))
        for module in pack["modules"]:
            self.assertTrue(os.path.isfile(os.path.join(root, f"{module}.py")), module)

    def test_fixed_rfft_inverse_descriptor_coverage(self):
        path = os.path.join(HERE, "descriptors", "TransformFunctions", "rfft_fixed.yaml")
        with open(path, encoding="utf-8") as handle:
            docs = list(yaml.load_all(handle, Loader=_UniqueLoader))
        sizes = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
        expected = set(product(("q15", "q31"), sizes, (0, 1), ("full", "near_zero", "edges")))
        actual = {(doc["entry"].removeprefix("arm_rfft_"), doc["params"]["n"],
                   doc["params"]["bitrev"], doc["params"]["values"]) for doc in docs}
        self.assertEqual(len(docs), len(expected))
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
