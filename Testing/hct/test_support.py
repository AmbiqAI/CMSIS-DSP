import importlib.util
import json
import pathlib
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


@unittest.skipIf(np is None, "needs numpy")
class SupportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pack = types.ModuleType("helia_core_tester.pack")
        pack.CaseSpec = lambda **kwargs: kwargs
        pack.Buffer = pack.Instance = lambda *args, **kwargs: (args, kwargs)
        pack.PackError = ValueError
        package = types.ModuleType("hct_support_pack")
        package.__path__ = [str(HERE)]
        modules = {"helia_core_tester": types.ModuleType("helia_core_tester"), "helia_core_tester.pack": pack,
                   "hct_support_pack": package}
        with mock.patch.dict(sys.modules, modules):
            for name in ("basic_math", "support"):
                spec = importlib.util.spec_from_file_location(f"hct_support_pack.{name}", HERE / f"{name}.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
        cls.module = module
        functions = json.loads((HERE / "kernel_contracts.json").read_text())["functions"]
        cls.files = module.descriptors(types.SimpleNamespace(functions={f["name"]: f for f in functions}))

    def test_descriptors_match_committed_files(self):
        for path in ("SupportFunctions/convert.yaml", "SupportFunctions/typecast.yaml"):
            text = "---\n".join(yaml.safe_dump(d, sort_keys=False, default_flow_style=False, allow_unicode=True)
                                for d in self.files[path])
            self.assertEqual(text, (HERE / "descriptors" / path).read_text(), path)

    def test_f16_conversions_and_typecast_compare_exactly(self):
        docs = self.files["SupportFunctions/convert.yaml"] + self.files["SupportFunctions/typecast.yaml"]
        half = [d for d in docs if "f16" in d["entry"]]
        self.assertTrue(half)
        self.assertEqual({d["entry"] for d in half},
                         {"arm_f16_to_float", "arm_f16_to_f64", "arm_float_to_f16", "arm_f64_to_f16",
                          "arm_q15_to_f16", "arm_typecast_f16_s16"})
        for doc in half:
            self.assertEqual(doc.get("comparison"), {"atol": 0, "rtol": 0}, doc["name"])
        for doc in docs:
            if "f16" not in doc["entry"]:
                self.assertNotIn("comparison", doc, doc["name"])


if __name__ == "__main__":
    unittest.main()
