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
INFO_ENTRIES = {"arm_entropy_f16", "arm_entropy_f32", "arm_entropy_f64", "arm_kullback_leibler_f16",
                "arm_kullback_leibler_f32", "arm_kullback_leibler_f64", "arm_logsumexp_f16", "arm_logsumexp_f32",
                "arm_logsumexp_dot_prod_f16", "arm_logsumexp_dot_prod_f32", "arm_exponent_f32"}


def _case(entry, seed=1, **values):
    return types.SimpleNamespace(entry=entry, name="case", values=values, rng=np.random.default_rng(seed))


@unittest.skipIf(np is None, "needs numpy")
class StatisticsInfoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pack = types.ModuleType("helia_core_tester.pack")
        pack.CaseSpec = lambda **kwargs: kwargs
        pack.PackError = ValueError
        package = types.ModuleType("hct_statistics_pack")
        package.__path__ = [str(HERE)]
        modules = {"helia_core_tester": types.ModuleType("helia_core_tester"), "helia_core_tester.pack": pack,
                   "hct_statistics_pack": package}
        with mock.patch.dict(sys.modules, modules):
            for name in ("basic_math", "statistics"):
                spec = importlib.util.spec_from_file_location(f"hct_statistics_pack.{name}", HERE / f"{name}.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
        cls.st = module
        functions = json.loads((HERE / "kernel_contracts.json").read_text())["functions"]
        cls.contracts = types.SimpleNamespace(functions={f["name"]: f for f in functions})
        cls.files = module.descriptors(cls.contracts)

    def test_descriptors_match_committed_files(self):
        for path in ("StatisticsFunctions/entropy.yaml", "StatisticsFunctions/kullback_leibler.yaml",
                     "StatisticsFunctions/logsumexp.yaml", "StatisticsFunctions/logsumexp_dot_prod.yaml",
                     "SVMFunctions/exponent.yaml"):
            text = "---\n".join(yaml.safe_dump(d, sort_keys=False, default_flow_style=False, allow_unicode=True)
                                for d in self.files[path])
            self.assertEqual(text, (HERE / "descriptors" / path).read_text(), path)

    def test_every_entry_is_generated_and_exclusions_are_real_names(self):
        with mock.patch.object(self.st, "EXCLUDED", {}):
            docs = [d for docs in self.st.descriptors(self.contracts).values() for d in docs]
        self.assertTrue(INFO_ENTRIES <= {d["entry"] for d in docs})
        names = [d["name"] for d in docs]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(set(self.st.EXCLUDED) <= set(names))
        kept = {d["name"] for docs in self.files.values() for d in docs}
        self.assertFalse(kept & set(self.st.EXCLUDED))

    def test_logsumexp_takes_no_empty_block(self):
        docs = [d for docs in self.files.values() for d in docs if "logsumexp" in d["entry"]]
        self.assertTrue(docs)
        self.assertTrue(all(d["params"]["n"] >= 1 for d in docs))
        for generator, entry in ((self.st.logsumexp, "arm_logsumexp_f32"),
                                 (self.st.logsumexp_dot_prod, "arm_logsumexp_dot_prod_f16")):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                generator(_case(entry, n=0, values="unit"))

    def test_probabilities_are_positive_and_finite(self):
        for suffix in ("f16", "f32", "f64"):
            for kind in self.st.INFO_KINDS["kullback_leibler"]:
                spec = self.st.kullback_leibler(_case(f"arm_kullback_leibler_{suffix}", n=19, values=kind))
                a, b = spec["arrays"]["pSrcA"], spec["arrays"]["pSrcB"]
                self.assertEqual(a.dtype, self.st.INFO_DTYPES[suffix])
                self.assertTrue(np.all(a > 0) and np.all(b > 0) and np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
                if kind == "equal":
                    np.testing.assert_array_equal(a, b)
            info = np.finfo(self.st.INFO_DTYPES[suffix])
            sub = self.st.kullback_leibler(_case(f"arm_kullback_leibler_{suffix}", n=8, values="subnormal"))
            self.assertIn(info.smallest_subnormal, sub["arrays"]["pSrcA"])
            ones = self.st.entropy(_case(f"arm_entropy_{suffix}", n=5, values="ones"))["arrays"]["pSrcA"]
            np.testing.assert_array_equal(ones, np.ones(5))
            self.assertEqual(self.st.entropy(_case(f"arm_entropy_{suffix}", n=0, values="prob"))["arrays"]["pSrcA"].size, 0)

    def test_dot_prod_compares_its_scratch(self):
        spec = self.st.logsumexp_dot_prod(_case("arm_logsumexp_dot_prod_f32", n=9, values="wide"))
        self.assertEqual(spec["outputs"], {"return": 1, "pTmpBuffer": 9})
        self.assertEqual(spec["arrays"]["pTmpBuffer"].size, 9)

    def test_refuses_bad_parameters(self):
        bad = [(self.st.entropy, "arm_entropy_f32", {"n": -1, "values": "prob"}),
               (self.st.entropy, "arm_entropy_f32", {"n": 3, "values": "equal"}),
               (self.st.entropy, "arm_entropy_f32", {"n": True, "values": "prob"}),
               (self.st.entropy, "arm_kullback_leibler_f32", {"n": 3, "values": "prob"}),
               (self.st.kullback_leibler, "arm_kullback_leibler_q15", {"n": 3, "values": "prob"}),
               (self.st.logsumexp, "arm_logsumexp_f64", {"n": 3, "values": "unit"}),
               (self.st.logsumexp, "arm_logsumexp_f32", {"n": 5000, "values": "unit"}),
               (self.st.logsumexp_dot_prod, "arm_logsumexp_dot_prod_f32", {"n": 3, "values": "prob"}),
               (self.st.exponent, "arm_exponent_f32", {"x": 1.0, "nb": 0}),
               (self.st.exponent, "arm_exponent_f32", {"x": 1.0, "nb": True}),
               (self.st.exponent, "arm_exponent_f32", {"x": 1, "nb": 2}),
               (self.st.exponent, "arm_exponent_f32", {"x": float("inf"), "nb": 2}),
               (self.st.exponent, "arm_exponent_f32", {"x": 0.1, "nb": 2}),
               (self.st.exponent, "arm_entropy_f32", {"x": 1.0, "nb": 2})]
        for generator, entry, values in bad:
            with self.subTest(entry=entry, values=values), self.assertRaises(ValueError):
                generator(_case(entry, **values))

    def test_exponent_values_are_float32(self):
        docs = self.files["SVMFunctions/exponent.yaml"]
        for doc in docs:
            spec = self.st.exponent(_case(doc["entry"], **doc["params"]))
            self.assertEqual(spec["outputs"], {"return": 1})


if __name__ == "__main__":
    unittest.main()
