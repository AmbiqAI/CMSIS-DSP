import collections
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
DESCRIPTORS = "QuaternionMathFunctions/quaternion.yaml"


class _PackError(ValueError):
    pass


def _load():
    pack = types.ModuleType("helia_core_tester.pack")
    pack.CaseSpec = lambda **kwargs: kwargs
    pack.PackError = _PackError
    stubs = {"helia_core_tester": types.ModuleType("helia_core_tester"), "helia_core_tester.pack": pack}
    if np is None:
        stubs["numpy"] = types.ModuleType("numpy")
    spec = importlib.util.spec_from_file_location("quaternion", HERE / "quaternion.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


quaternion = _load()
FUNCTIONS = {f["name"]: f for f in json.loads((HERE / "kernel_contracts.json").read_text())["functions"]}


def _case(entry, params, seed=0):
    contract = {p["name"]: p["type"] for p in FUNCTIONS[entry]["params"]}

    def param(name):
        if name not in contract:
            raise _PackError(name)
        element = contract[name].replace("const", "").replace("*", "").strip()
        return types.SimpleNamespace(name=name, element=element)

    return types.SimpleNamespace(name="case", entry=entry, values=params, param=param,
                                 rng=np.random.default_rng(seed) if np is not None else None)


def _branch(r):
    if r[0] + r[4] + r[8] > 0:
        return "w"
    if r[0] > r[4] and r[0] > r[8]:
        return "x"
    return "y" if r[4] > r[8] else "z"


class QuaternionDescriptorTest(unittest.TestCase):
    def test_descriptors_match_contracts_and_committed_file(self):
        docs = quaternion.descriptors(types.SimpleNamespace(functions=FUNCTIONS))[DESCRIPTORS]
        text = "---\n".join(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False, allow_unicode=True)
                            for doc in docs)
        self.assertEqual(text, (HERE / "descriptors" / DESCRIPTORS).read_text())
        names = {doc["name"] for doc in docs}
        self.assertEqual(len(docs), len(names))
        self.assertFalse(names & set(quaternion.EXCLUDED))
        self.assertTrue(all(name.startswith("quaternion_product") and reason
                            for name, reason in quaternion.EXCLUDED.items()))
        self.assertEqual(set(collections.Counter(doc["entry"] for doc in docs)), set(quaternion.OPS))
        self.assertEqual({e for e in FUNCTIONS if e.startswith(("arm_quaternion", "arm_rotation2quaternion"))},
                         set(quaternion.OPS))
        for entry in quaternion.OPS:
            if entry == "arm_quaternion_product_single_f32":
                continue
            counts = {doc["params"]["n"] for doc in docs if doc["entry"] == entry}
            self.assertTrue({0, 1, 3, 4, 5, 8}.issubset(counts), entry)
        self.assertEqual(quaternion.descriptors(types.SimpleNamespace(functions={})), {})

    def test_axes_are_twelve_distinct_unit_rotations(self):
        self.assertEqual(len(quaternion.AXES), 12)
        self.assertTrue(all(sum(c * c for c in q) == 1.0 for q in quaternion.AXES))
        self.assertFalse({tuple(-c for c in q) for q in quaternion.AXES} & set(quaternion.AXES))


@unittest.skipIf(np is None, "needs numpy")
class QuaternionGeneratorTest(unittest.TestCase):
    def test_every_descriptor_generates_its_sizes(self):
        docs = quaternion.descriptors(types.SimpleNamespace(functions=FUNCTIONS))[DESCRIPTORS]
        for doc in docs:
            inputs, output, width_in, width_out = quaternion.OPS[doc["entry"]]
            spec = quaternion.quaternion(_case(doc["entry"], doc["params"]))
            n = doc["params"].get("n", 1)
            self.assertEqual(spec["output"], output)
            self.assertEqual(spec["output_count"], width_out * n)
            self.assertEqual(set(spec["arrays"]), set(inputs))
            for array in spec["arrays"].values():
                self.assertEqual(array.dtype, np.float32)
                self.assertEqual(array.size, width_in * n)
                self.assertTrue(np.isfinite(array).all())
            if doc["entry"] in quaternion.NONZERO:
                self.assertTrue(spec["arrays"][inputs[0]].reshape(-1, 4).any(axis=1).all(), doc["name"])

    def test_rotation_kinds_reach_their_branch(self):
        for kind in "wxyz":
            for seed in range(20):
                spec = quaternion.quaternion(_case("arm_rotation2quaternion_f32", {"n": 17, "values": kind}, seed))
                rotations = spec["arrays"]["pInputRotations"].reshape(-1, 9)
                self.assertEqual({_branch(r) for r in rotations}, {kind}, (kind, seed))
        spec = quaternion.quaternion(_case("arm_rotation2quaternion_f32", {"n": 7, "values": "ties"}))
        self.assertEqual({_branch(r) for r in spec["arrays"]["pInputRotations"].reshape(-1, 9)}, set("wxyz"))

    def test_refuses_bad_parameters(self):
        bad = (("arm_quaternion_norm_f32", {"n": -1, "values": "unit"}),
               ("arm_quaternion_norm_f32", {"n": True, "values": "unit"}),
               ("arm_quaternion_norm_f32", {"n": 2.0, "values": "unit"}),
               ("arm_quaternion_norm_f32", {"n": 2, "values": "axes"}),
               ("arm_quaternion_norm_f32", {"n": 2}),
               ("arm_quaternion2rotation_f32", {"n": 2, "values": "wide"}),
               ("arm_rotation2quaternion_f32", {"n": 2, "values": "edges"}),
               ("arm_quaternion_product_single_f32", {"n": 2, "values": "unit"}))
        for entry, params in bad:
            with self.subTest(entry=entry, params=params), self.assertRaises(_PackError):
                quaternion.quaternion(_case(entry, params))
        case = _case("arm_quaternion_norm_f32", {"n": 1, "values": "unit"})
        case.entry = "arm_quaternion_norm_f16"
        with self.assertRaises(_PackError):
            quaternion.quaternion(case)
        case = _case("arm_quaternion_norm_f32", {"n": 1, "values": "unit"})
        case.param = lambda name: types.SimpleNamespace(name=name, element="float64_t")
        with self.assertRaises(_PackError):
            quaternion.quaternion(case)


if __name__ == "__main__":
    unittest.main()
