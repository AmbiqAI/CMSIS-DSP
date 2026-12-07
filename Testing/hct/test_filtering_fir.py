"""filtering_fir.py: its descriptors are the committed ones, and its generators refuse what the kernels do not take.

    python -m unittest discover -s Testing/hct -p "test_*.py" -v
"""

import importlib.util
import json
import os
import sys
import types
import unittest
from unittest import mock

import yaml

try:
    import numpy as np
except ImportError:
    np = None

HERE = os.path.dirname(os.path.abspath(__file__))


class _Error(ValueError):
    pass


def _load():
    pack = types.ModuleType("helia_core_tester.pack")
    pack.CaseSpec = lambda **kwargs: kwargs
    pack.Instance = lambda **kwargs: kwargs
    pack.Buffer = lambda count: ("Buffer", count)
    pack.PackError = _Error
    spec = importlib.util.spec_from_file_location("filtering_fir", os.path.join(HERE, "filtering_fir.py"))
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"helia_core_tester": types.ModuleType("helia_core_tester"),
                                       "helia_core_tester.pack": pack}):
        spec.loader.exec_module(module)
    return module


@unittest.skipIf(np is None, "needs numpy")
class FilteringFirTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load()
        with open(os.path.join(HERE, "kernel_contracts.json"), encoding="utf-8") as handle:
            cls.functions = {f["name"]: f for f in json.load(handle)["functions"]}
        cls.generators = {}

        class Registry:
            def generator(self, key, build, entries):
                for entry in entries:
                    cls.generators[entry] = build

            def descriptor_source(self, source):
                pass

        cls.module.register(Registry())

    def case(self, entry, cpu="cortex-m4", **values):
        return types.SimpleNamespace(name="case", entry=entry, values=values, rng=np.random.default_rng(3),
                                     target_cpu=cpu)

    def test_descriptors_are_committed_and_cover_every_entry(self):
        files = self.module.descriptors(types.SimpleNamespace(functions=self.functions))
        for rel, docs in files.items():
            with open(os.path.join(HERE, "descriptors", rel), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "---\n".join(
                    yaml.safe_dump(d, sort_keys=False, default_flow_style=False, allow_unicode=True) for d in docs))
        docs = [d for group in files.values() for d in group]
        self.assertEqual(len({d["name"] for d in docs}), len(docs))
        wanted = {n for n in self.functions if n.startswith(("arm_fir_", "arm_lms_"))}
        self.assertEqual({d["entry"] for d in docs}, wanted)
        self.assertEqual(set(self.generators), wanted)
        for entry in wanted - {e for e in wanted if "_init_" in e}:
            self.assertTrue(any(d["entry"] == entry and d["params"].get("stream") for d in docs), entry)

    def test_every_case_gives_every_parameter(self):
        files = self.module.descriptors(types.SimpleNamespace(functions=self.functions))
        for doc in (d for group in files.values() for d in group):
            for cpu in ("cortex-m55", "cortex-m4"):
                spec = self.generators[doc["entry"]](self.case(doc["entry"], cpu, **doc["params"]))
                given = set(spec["arrays"]) | set(spec["scalars"]) | set(spec["instances"])
                given |= {spec["output"]} if spec.get("output") else {o for o in spec["outputs"] if "." not in o}
                self.assertEqual({p["name"] for p in self.functions[doc["entry"]]["params"]}, given, doc["name"])

    def test_helium_fir_state_holds_the_history_at_both_offsets(self):
        spec = self.module.fir(self.case("arm_fir_f32", taps=5, n=8, values="unit", stream=1))
        state = spec["instances"]["S"]["args"]["pState"]
        self.assertEqual(len(state), 8 + 2 * 8 - 1)
        np.testing.assert_array_equal(state[:4], state[8:12])
        self.assertTrue(np.all(state[4:8] == 0))
        spec = self.module.fir(self.case("arm_fir_q31", taps=9, n=17, values="full", stream=1))
        state = spec["instances"]["S"]["args"]["pState"]
        np.testing.assert_array_equal(state[:8], state[40:48])
        with self.assertRaises(_Error):
            self.module.fir(self.case("arm_fir_f32", taps=9, n=4, values="unit", stream=1))

    def test_state_buffers_follow_the_target(self):
        for cpu, size in (("cortex-m55", 8 + 2 * 5 - 1), ("cortex-m4", 7 + 5 - 1)):
            spec = self.module.fir(self.case("arm_fir_f32", cpu, taps=7, n=5, values="unit"))
            self.assertEqual(spec["instances"]["S"]["args"]["pState"], ("Buffer", size))
        spec = self.module.fir_init(self.case("arm_fir_init_q15", taps=6, n=7, values="full"))
        self.assertEqual(spec["outputs"]["pState"], 12)
        self.assertEqual(spec["output_capacities"]["pState"], 13)
        self.assertEqual(len(spec["arrays"]["pCoeffs"]), 8)

    def test_documented_input_scaling(self):
        spec = self.module.fir(self.case("arm_fir_q31", taps=9, n=64, values="full"))
        self.assertTrue(np.all(np.abs(spec["arrays"]["pSrc"].astype(np.int64)) <= 2 ** 27))
        spec = self.module.lms(self.case("arm_lms_q31", taps=16, n=64, values="full", post_shift=0))
        self.assertTrue(np.all(np.abs(spec["arrays"]["pSrc"].astype(np.int64)) <= 2 ** 27))
        self.assertGreater(np.max(np.abs(spec["arrays"]["pRef"].astype(np.int64))), 2 ** 28)

    def test_lms_norm_stream_state(self):
        spec = self.module.lms_norm(self.case("arm_lms_norm_q15", taps=4, n=8, values="full", post_shift=0,
                                              stream=1))
        args = spec["instances"]["S"]["args"]
        self.assertEqual(len(args["recipTable"]), 64)
        self.assertEqual(args["recipTable"][0], 0x7F03)
        self.assertTrue(-32768 <= args["energy"] <= 32767)

    def test_every_helium_fir_dispatch_has_a_case(self):
        """The tap-count (and for q31 29-32, blockSize) routes of the Helium arm_fir_* in Source/FilteringFunctions."""
        q31_29_32 = lambda t, n: 29 <= t <= 32 and n >= 32 and n % 4 == 0
        f_tail = lambda low, high: lambda t, n: t > 8 and low < (t - 8 - 1) % 8 + 1 <= high
        routes = {
            "arm_fir_q31": [lambda t, n, a=a: a <= t <= a + 3 for a in range(1, 29, 4)]
            + [q31_29_32, lambda t, n: 29 <= t <= 32 and not q31_29_32(t, n), lambda t, n: t > 32],
            "arm_fir_q15": [lambda t, n, a=a: a <= t <= a + 7 for a in (1, 9, 17, 25)] + [lambda t, n: t > 32],
            "arm_fir_q7": [lambda t, n, a=a: a <= t <= a + 15 for a in (1, 17, 33, 49)] + [lambda t, n: t > 64],
            "arm_fir_f32": [lambda t, n: t <= 4, lambda t, n: 5 <= t <= 8, f_tail(0, 4), f_tail(4, 8),
                            lambda t, n: t > 16],
        }
        routes["arm_fir_f16"] = routes["arm_fir_f32"]
        docs = [d for d in self.module.descriptors(types.SimpleNamespace(functions=self.functions))[
            "FilteringFunctions/fir.yaml"] if d["params"]["n"] > 0]
        for entry, tests in routes.items():
            shapes = {(d["params"]["taps"], d["params"]["n"]) for d in docs if d["entry"] == entry}
            for index, route in enumerate(tests):
                self.assertTrue(any(route(t, n) for t, n in shapes), f"{entry} route {index}")

    def test_lms_post_shift_bounds(self):
        for op in ("lms", "lms_norm"):
            for suffix, top in (("q15", 14), ("q31", 30)):
                for entry, build in ((f"arm_{op}_{suffix}", self.generators[f"arm_{op}_{suffix}"]),
                                     (f"arm_{op}_init_{suffix}", self.generators[f"arm_{op}_init_{suffix}"])):
                    build(self.case(entry, taps=4, n=4, values="full", post_shift=top))
                    for shift in (top + 1, top + 2, -1):
                        with self.assertRaises(_Error, msg=f"{entry} {shift}"):
                            build(self.case(entry, taps=4, n=4, values="full", post_shift=shift))

    def test_refusals(self):
        bad = (
            (self.module.fir, "arm_fir_q15", dict(taps=5, n=4, values="full")),
            (self.module.fir, "arm_fir_q15", dict(taps=2, n=4, values="full")),
            (self.module.fir, "arm_fir_f32", dict(taps=0, n=4, values="unit")),
            (self.module.fir, "arm_fir_f32", dict(taps=4, n=-1, values="unit")),
            (self.module.fir, "arm_fir_f32", dict(taps=4, n=4, values="full")),
            (self.module.fir, "arm_fir_f32", dict(taps=4, n=4, values="unit", stream=2)),
            (self.module.fir, "arm_fir_fast_f32", dict(taps=4, n=4, values="unit")),
            (self.module.decimate, "arm_fir_decimate_f32", dict(taps=4, M=3, n=4, values="unit")),
            (self.module.decimate, "arm_fir_decimate_f32", dict(taps=4, M=2, n=4, values="unit", bad=1)),
            (self.module.decimate, "arm_fir_decimate_f32", dict(taps=4, M=0, n=4, values="unit")),
            (self.module.interpolate, "arm_fir_interpolate_q15", dict(L=1, phase=4, n=4, values="full", bad=1)),
            (self.module.interpolate, "arm_fir_interpolate_q15", dict(L=256, phase=4, n=4, values="full")),
            (self.module.interpolate_init, "arm_fir_interpolate_init_q15", dict(L=2, phase=4, n=4, values="full",
                                                                                 bad=1)),
            (self.module.sparse, "arm_fir_sparse_q7", dict(taps=0, max_delay=4, n=4, values="full")),
            (self.module.sparse, "arm_fir_sparse_q7", dict(taps=2, max_delay=4, n=0, values="full")),
            (self.module.lms, "arm_lms_q15", dict(taps=4, n=4, values="full", post_shift=16)),
            (self.module.lattice, "arm_fir_lattice_q31", dict(stages=0, n=4, values="full")),
        )
        for build, entry, values in bad:
            with self.assertRaises(_Error, msg=f"{entry} {values}"):
                build(self.case(entry, **values))


if __name__ == "__main__":
    unittest.main()
