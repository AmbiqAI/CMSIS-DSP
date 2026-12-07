import importlib.util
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


class _PackError(ValueError):
    pass


def _load():
    pack = types.ModuleType("helia_core_tester.pack")
    pack.CaseSpec = lambda **kwargs: kwargs
    pack.Instance = lambda **kwargs: kwargs
    pack.PackError = _PackError
    stubs = {"helia_core_tester": types.ModuleType("helia_core_tester"), "helia_core_tester.pack": pack}
    spec = importlib.util.spec_from_file_location("svm_bayes", HERE / "svm_bayes.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def _descriptors(path):
    return [d for d in yaml.safe_load_all((HERE / "descriptors" / path).read_text()) if d]


def _case(doc, seed):
    return types.SimpleNamespace(name=doc["name"], entry=doc["entry"], values=doc["params"],
                                 rng=np.random.default_rng(seed))


@unittest.skipIf(np is None, "needs numpy")
class SvmAgainstTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svm_bayes = _load()
        cls.docs = [d for d in _descriptors("SVMFunctions/svm.yaml") if d["params"].get("values", "").startswith("against")]

    def test_every_kernel_has_against_cases(self):
        kernels = {d["entry"].split("_")[2] for d in self.docs}
        self.assertEqual(kernels, set(self.svm_bayes.KERNELS))

    def test_intercept_alone_picks_the_other_class(self):
        sb = self.svm_bayes
        for doc in self.docs:
            kernel = doc["entry"].split("_")[2]
            for seed in range(8):
                with self.subTest(case=doc["name"], seed=seed):
                    spec = sb.svm(_case(doc, seed))
                    args = spec["instances"]["S"]["args"]
                    dim, nsv = args["vectorDimension"], args["nbOfSupportVectors"]
                    sv = args["supportVectors"].reshape(nsv, dim)
                    params = {k: args[k] for k in ("degree", "coef0", "gamma") if k in args}
                    decision, safety = sb.against_decision(kernel, spec["arrays"]["in"], sv,
                                                           args["dualCoefficients"], args["intercept"], params)
                    classes = args["classes"]
                    with_sum = classes[0 if decision <= 0 else 1]
                    without_sum = classes[0 if args["intercept"] <= 0 else 1]
                    self.assertNotEqual(with_sum, without_sum)
                    self.assertEqual(decision > 0, doc["params"]["values"] == "against_pos")
                    self.assertGreater(safety, 0.0)
                    self.assertGreaterEqual(abs(decision), safety)
                    self.assertGreaterEqual(abs(args["intercept"]), safety)

    def test_against_rejects_other_shapes(self):
        doc = dict(self.docs[0], params=dict(self.docs[0]["params"], nsv=2, dim=3))
        with self.assertRaises(_PackError):
            self.svm_bayes.svm(_case(doc, 0))


@unittest.skipIf(np is None, "needs numpy")
class BayesEpsilonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svm_bayes = _load()

    def _docs(self, suffix):
        sb = self.svm_bayes
        entry = f"arm_gaussian_naive_bayes_predict_{suffix}"
        docs = [{"name": f"{suffix}_c{c}_d{d}_{draw}", "entry": entry,
                 "params": {"classes": c, "dim": d, "values": "clear", "draw": draw}}
                for c, d in sb.BAYES_SHAPES for draw in range(sb.DRAWS)]
        return docs + [{"name": f"{suffix}_c{c}_d{d}_tie", "entry": entry,
                        "params": {"classes": c, "dim": d, "values": "tie", "draw": 0}}
                       for c, d in sb.BAYES_TIE_SHAPES]

    def test_epsilon_changes_every_generated_variance(self):
        for suffix, dtype in self.svm_bayes.DTYPES.items():
            for doc in self._docs(suffix):
                for seed in range(4):
                    with self.subTest(case=doc["name"], seed=seed):
                        instance = self.svm_bayes.bayes(_case(doc, seed))["instances"]["S"]["args"]
                        sigma = instance["sigma"].astype(dtype)
                        self.assertTrue(np.all((sigma >= 0.25) & (sigma <= 2.0)))
                        self.assertTrue(np.all(sigma + dtype(instance["epsilon"]) != sigma))

    def test_f16_epsilon_changes_every_half_variance_in_range(self):
        values = np.arange(0x7C00, dtype=np.uint16).view(np.float16)
        sigma = values[(values >= 0.25) & (values <= 2.0)]
        self.assertEqual(sigma[-1], np.float16(2.0))
        epsilon = np.float16(self.svm_bayes.BAYES_EPSILON["f16"])
        self.assertTrue(np.all(sigma + epsilon != sigma))


if __name__ == "__main__":
    unittest.main()
