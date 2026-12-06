import importlib.util
import json
import pathlib
import re
import sys
import types
import unittest
from unittest import mock

import yaml

try:
    import numpy as np
except ImportError:
    np = None

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / "Source" / "WindowFunctions"


@unittest.skipIf(np is None, "needs numpy")
class WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pack = types.ModuleType("helia_core_tester.pack")
        pack.CaseSpec = lambda **kwargs: kwargs
        pack.PackError = ValueError
        spec = importlib.util.spec_from_file_location("window", HERE / "window.py")
        cls.module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"helia_core_tester": types.ModuleType("helia_core_tester"),
                                           "helia_core_tester.pack": pack}):
            spec.loader.exec_module(cls.module)
        functions = json.loads((HERE / "kernel_contracts.json").read_text())["functions"]
        cls.contracts = {f["name"]: f for f in functions}

    def test_every_source_window_is_covered(self):
        sources = {p.stem for p in SOURCE.glob("arm_*.c")}
        self.assertEqual(sources, set(self.module.ENTRIES))
        for entry in self.module.ENTRIES:
            self.assertEqual([(p["name"], p["direction"]) for p in self.contracts[entry]["params"]],
                             [("pDst", "out"), ("blockSize", "in")])

    def test_descriptors_match_committed_files(self):
        module = self.module
        files = module.descriptors(types.SimpleNamespace(functions=self.contracts))
        self.assertEqual(set(files), {f"WindowFunctions/{w}.yaml" for w in module.WINDOWS})
        committed = {p.relative_to(HERE / "descriptors").as_posix()
                     for p in (HERE / "descriptors" / "WindowFunctions").glob("*.yaml")}
        self.assertEqual(committed, set(files))
        names = set()
        for path, docs in files.items():
            text = "---\n".join(yaml.safe_dump(d, sort_keys=False, default_flow_style=False, allow_unicode=True)
                                for d in docs)
            self.assertEqual(text, (HERE / "descriptors" / path).read_text())
            names.update(d["name"] for d in docs)
            sizes = {(d["entry"], d["params"]["n"]) for d in docs}
            self.assertEqual(len(sizes), len(docs))
        self.assertEqual(len(names), len(module.ENTRIES) * len(module.SIZES) - len(module.EXCLUDED))
        self.assertTrue(set(module.EXCLUDED).issubset({f"window_{w}_{s}_n{n}" for w, s in module.ENTRIES.values()
                                                       for n in module.SIZES}))
        self.assertTrue({0, 1}.issubset(module.SIZES))
        self.assertTrue(any(n % 2 for n in module.SIZES if n > 1) and any(n % 2 == 0 for n in module.SIZES if n))
        self.assertEqual(module.descriptors(types.SimpleNamespace(functions={})), {})

    def test_case_and_validation(self):
        module = self.module
        case = types.SimpleNamespace(entry="arm_hft95_f64", name="case", values={"n": 17})
        self.assertEqual(module.window(case), {"arrays": {}, "output": "pDst", "output_count": 17,
                                               "scalars": {"blockSize": 17}})
        case.values = {"n": 0}
        self.assertEqual(module.window(case)["output_count"], 0)
        for n in (-1, True, 1.0, "3", None, max(module.SIZES) + 1):
            with self.assertRaises(ValueError):
                module.window(types.SimpleNamespace(entry="arm_hanning_f32", name="case", values={"n": n}))
        for entry in ("arm_hanning_f16", "arm_hamming_distance", "arm_hanning"):
            with self.assertRaises(ValueError):
                module.window(types.SimpleNamespace(entry=entry, name="case", values={"n": 4}))

    def test_entry_names_follow_the_window_list(self):
        for entry, (name, suffix) in self.module.ENTRIES.items():
            self.assertRegex(entry, rf"^arm_{re.escape(name)}_{suffix}$")


if __name__ == "__main__":
    unittest.main()
