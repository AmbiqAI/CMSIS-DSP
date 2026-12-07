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
SOURCE = HERE.parent.parent / "Source" / "FilteringFunctions"


def _load(name):
    pack = types.ModuleType("helia_core_tester.pack")
    pack.CaseSpec = lambda **kwargs: kwargs
    pack.Instance = lambda **kwargs: kwargs
    pack.PackError = ValueError
    package = types.ModuleType("hct_pack_under_test")
    package.__path__ = [str(HERE)]
    spec = importlib.util.spec_from_file_location(f"hct_pack_under_test.{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"helia_core_tester": types.ModuleType("helia_core_tester"),
                                       "helia_core_tester.pack": pack, "hct_pack_under_test": package,
                                       spec.name: module}):
        spec.loader.exec_module(module)
    return module


class InitContractTest(unittest.TestCase):
    def test_init_state_is_an_out_pointer_the_pack_cannot_seed(self):
        """The init entries' pState is `out`, so an entry case cannot give it contents: clearing is checked through
        the processing cases, whose init is handed a sentinel-filled state."""
        functions = {f["name"]: f for f in json.loads((HERE / "kernel_contracts.json").read_text())["functions"]}
        inits = [name for name in functions if name.startswith(("arm_biquad_cascade_", "arm_biquad_cas_df1_32x64",
                                                                 "arm_iir_lattice_init_")) and "_init_" in name]
        self.assertTrue(inits)
        for name in inits:
            directions = {p["name"]: p["direction"] for p in functions[name]["params"]}
            self.assertEqual(directions["pState"], "out", name)
        for suffix in ("f32", "q15", "q31"):
            directions = {p["name"]: p["direction"] for p in functions[f"arm_iir_lattice_init_{suffix}"]["params"]}
            self.assertEqual(directions["S"], "in")

    def test_inits_clear_the_state(self):
        for name in ("arm_biquad_cascade_df1_init_f32", "arm_biquad_cascade_df1_init_q15",
                     "arm_biquad_cascade_df1_init_q31", "arm_biquad_cas_df1_32x64_init_q31",
                     "arm_biquad_cascade_df2T_init_f32", "arm_biquad_cascade_df2T_init_f64",
                     "arm_biquad_cascade_stereo_df2T_init_f32", "arm_iir_lattice_init_f32",
                     "arm_iir_lattice_init_q15", "arm_iir_lattice_init_q31"):
            path = SOURCE / f"{name.replace('_cas_df1_', '_cascade_df1_')}.c"
            self.assertIn("memset(pState, 0,", path.read_text(), name)


@unittest.skipIf(np is None, "needs numpy")
class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load("filtering_iir")
        functions = json.loads((HERE / "kernel_contracts.json").read_text())["functions"]
        cls.contracts = types.SimpleNamespace(functions={f["name"]: f for f in functions})

    def _case(self, entry, cpu="cortex-m4", **values):
        return types.SimpleNamespace(name="case", entry=entry, values=values, rng=np.random.default_rng(3),
                                     target_cpu=cpu)

    def test_descriptors_match_committed_files(self):
        files = self.module.descriptors(self.contracts)
        for path, docs in files.items():
            text = "---\n".join(yaml.safe_dump(d, sort_keys=False, default_flow_style=False, allow_unicode=True)
                                for d in docs)
            self.assertEqual(text, (HERE / "descriptors" / path).read_text(), path)
            self.assertEqual(len(docs), len({d["name"] for d in docs}), path)

    def test_biquad_init_cases_hand_the_init_a_sentinel_state(self):
        module = self.module
        for entry, (structure, init, suffix, _, nstate, _) in module.BIQUADS.items():
            values = {"mode": "init", "stages": 3, "block": 5, "values": "unit" if suffix in module.FLOATS else "full"}
            if suffix not in module.FLOATS:
                values["shift"] = 1
            instance = module.biquad(self._case(entry, **values))["instances"]["S"]
            self.assertEqual(instance["init"], init, entry)
            state = instance["args"]["pState"]
            dtype = np.int64 if structure == "df1_32x64" else module.DTYPES[suffix]
            self.assertEqual(state.dtype, np.dtype(dtype), entry)
            self.assertEqual(state.size, nstate * 3, entry)
            self.assertTrue(np.all(state != 0), entry)

    def test_helium_df1_f32_init_cases_start_from_zero(self):
        spec = self.module.biquad(self._case("arm_biquad_cascade_df1_f32", "cortex-m55", mode="init", stages=2,
                                             block=4, values="unit"))
        instance = spec["instances"]["S"]
        self.assertNotIn("init", instance)
        self.assertTrue(np.all(instance["args"]["pState"] == 0))

    def test_lattice_init_cases_hand_the_init_a_sentinel_state(self):
        for suffix, entry in self.module.LATTICES.items():
            kind = "unit" if suffix in self.module.FLOATS else "full"
            instance = self.module.lattice(self._case(entry, mode="init", stages=3, block=5, values=kind))["instances"]["S"]
            self.assertEqual(instance["init"], f"arm_iir_lattice_init_{suffix}")
            state = instance["args"]["pState"]
            self.assertEqual(state.dtype, np.dtype(self.module.DTYPES[suffix]))
            self.assertEqual(state.size, 8)
            self.assertTrue(np.all(state != 0))

    def test_sentinel_state_rejects_bad_requests(self):
        for element, count in (("q7", 4), ("f16", 4), ("q15", 0), ("q15", -1), ("q15", True), ("q15", 2.0)):
            with self.assertRaises(ValueError):
                self.module._sentinel_state(element, count)
        self.assertEqual(self.module._sentinel_state("q63", 2).dtype, np.dtype(np.int64))


if __name__ == "__main__":
    unittest.main()
