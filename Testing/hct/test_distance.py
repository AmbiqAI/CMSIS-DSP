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


def _load():
    pack = types.ModuleType("helia_core_tester.pack")
    pack.CaseSpec = lambda **kwargs: kwargs
    pack.Instance = lambda **kwargs: kwargs
    pack.Output = lambda **kwargs: ("Output", kwargs)
    pack.PackError = ValueError
    spec = importlib.util.spec_from_file_location("distance", HERE / "distance.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"helia_core_tester": types.ModuleType("helia_core_tester"),
                                       "helia_core_tester.pack": pack}):
        spec.loader.exec_module(module)
    return module


dist = _load()


needs_numpy = unittest.skipUnless(np is not None, "the generators need numpy")


def _case(entry, seed=1, **values):
    return types.SimpleNamespace(entry=entry, name="case", values=values, rng=np.random.default_rng(seed) if np is not None else None)


class DistanceTest(unittest.TestCase):
    def test_descriptors_match_contracts_and_committed_files(self):
        functions = json.loads((HERE / "kernel_contracts.json").read_text())["functions"]
        contracts = types.SimpleNamespace(functions={f["name"]: f for f in functions})
        files = dist.descriptors(contracts)
        committed = sorted(p.name for p in (HERE / "descriptors" / dist.FAMILY).glob("*.yaml"))
        self.assertEqual(sorted(path.split("/")[1] for path in files), committed)
        names = []
        for path, docs in files.items():
            text = "---\n".join(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False, allow_unicode=True)
                                for doc in docs)
            self.assertEqual(text, (HERE / "descriptors" / path).read_text(), path)
            names += [doc["name"] for doc in docs]
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(set(names) & set(dist.EXCLUDED))
        entries = collections.Counter(doc["entry"] for docs in files.values() for doc in docs)
        family = {name for name in contracts.functions
                  if name.endswith("_distance") or "_distance_f" in name or name.startswith("arm_dtw_")}
        with mock.patch.object(dist, "EXCLUDED", {}):
            generated = {doc["entry"] for docs in dist.descriptors(contracts).values() for doc in docs}
        self.assertEqual(generated, family)
        self.assertEqual(family - set(entries), {"arm_jensenshannon_distance_f16"})
        self.assertEqual(dist.descriptors(types.SimpleNamespace(functions={})), {})

    @needs_numpy
    def test_float_cases(self):
        for entry in ("arm_cosine_distance_f16", "arm_euclidean_distance_f64", "arm_correlation_distance_f32"):
            for kind in dist.KINDS:
                spec = dist.float_distance(_case(entry, n=9, values=kind))
                dtype = dist._dtype(entry[-3:])
                self.assertEqual(spec["arrays"]["pA"].dtype, dtype)
                self.assertEqual(spec["arrays"]["pB"].shape, (9,))
                self.assertEqual(spec["scalars"], {"blockSize": 9})
        self.assertEqual(dist.float_distance(_case("arm_correlation_distance_f32", n=5, values="unit"))["outputs"],
                         {"return": 1, "pA": 5, "pB": 5})
        spec = dist.float_distance(_case("arm_minkowski_distance_f32", n=4, values="wide", order=3))
        self.assertEqual(spec["scalars"], {"blockSize": 4, "order": 3})
        self.assertTrue(np.all(np.abs(dist.float_distance(
            _case("arm_minkowski_distance_f16", n=255, values="wide", order=1))["arrays"]["pA"]) <= 4))

    @needs_numpy
    def test_jensenshannon_probabilities(self):
        for suffix in ("f16", "f32"):
            for kind in dist.JS_KINDS:
                spec = dist.float_distance(_case(f"arm_jensenshannon_distance_{suffix}", n=17, values=kind))
                a, b = spec["arrays"]["pA"], spec["arrays"]["pB"]
                self.assertTrue(np.all(a > 0) and np.all(b > 0) and np.all(np.isfinite(a + b)), kind)
                if kind == "equal":
                    np.testing.assert_array_equal(a, b)
            spec = dist.float_distance(_case(f"arm_jensenshannon_distance_{suffix}", n=8, values="subnormal"))
            self.assertIn(np.finfo(dist._dtype(suffix)).smallest_subnormal, spec["arrays"]["pA"])

    @needs_numpy
    def test_boolean_words_are_the_documented_count(self):
        for n, words in ((1, 1), (31, 1), (32, 1), (33, 2), (128, 4), (129, 5), (300, 10)):
            spec = dist.boolean_distance(_case("arm_yule_distance", n=n, values="random"))
            self.assertEqual(spec["arrays"]["pA"].dtype, np.uint32)
            self.assertEqual(spec["arrays"]["pA"].size, words)
        dense = dist.boolean_distance(_case("arm_dice_distance", n=4096, values="dense"))["arrays"]["pA"]
        ones = sum(bin(int(w)).count("1") for w in dense) / (dense.size * 32)
        self.assertGreater(ones, 0.85)
        equal = dist.boolean_distance(_case("arm_jaccard_distance", n=33, values="equal"))["arrays"]
        np.testing.assert_array_equal(equal["pA"], equal["pB"])

    def test_windows_follow_the_initialiser(self):
        self.assertEqual(dist._window("sakoe", 1, 3, 4), [[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1]])
        self.assertEqual(dist._window("slanted", 0, 2, 4), [[1, 0, 0, 0], [0, 0, 1, 0]])
        self.assertEqual(dist._window("slanted", 1, 3, 7)[1], [0, 0, 1, 1, 0, 0, 0])
        self.assertFalse(dist._reachable(dist._window("sakoe", 1, 4, 7)))
        self.assertTrue(dist._reachable(dist._window("slanted", 1, 4, 7)))

    def test_dtw_path_length(self):
        self.assertEqual(dist._path_length([[0, 1, 2], [1, 0, 1], [2, 1, 0]]), 3)
        self.assertEqual(dist._path_length([[0.0]]), 1)
        self.assertEqual(dist._path_length([[0, 1, 2, 3, 4]]), 5)
        self.assertEqual(dist._path_length([[0], [1], [2]]), 3)
        with self.assertRaises(ValueError):
            dist._path_length([[dist.F32_MAX, dist.F32_MAX], [dist.F32_MAX, 0.0]])

    def test_shape_refuses_non_integer_dimensions(self):
        for rows, cols in ((3.0, 3), (3, 3.0), (True, 1), (1, True)):
            with self.subTest(rows=rows, cols=cols), self.assertRaises(ValueError):
                dist._shape(_case("arm_dtw_path_f32", rows=rows, cols=cols), dist.DTW_SHAPES + dist.PATH_SHAPES)
        self.assertEqual(dist._shape(_case("arm_dtw_path_f32", rows=3, cols=3), dist.DTW_SHAPES), (3, 3))

    @needs_numpy
    def test_jensenshannon_operands_differ_at_one_element(self):
        for suffix in ("f16", "f32"):
            for kind in ("prob", "spread", "subnormal", "huge"):
                for seed in range(16):
                    with self.subTest(suffix=suffix, kind=kind, seed=seed):
                        spec = dist.float_distance(_case(f"arm_jensenshannon_distance_{suffix}", seed=seed, n=1,
                                                         values=kind))
                        self.assertNotEqual(spec["arrays"]["pA"][0], spec["arrays"]["pB"][0])
            info = np.finfo(dist._dtype(suffix))
            boundary = {"subnormal": info.smallest_subnormal, "huge": info.max / 2}
            for kind, value in boundary.items():
                spec = dist.float_distance(_case(f"arm_jensenshannon_distance_{suffix}", n=1, values=kind))
                self.assertEqual(spec["arrays"]["pA"][0], value.astype(dist._dtype(suffix)))

    @needs_numpy
    def test_jensenshannon_dominant_halves_the_mean(self):
        for suffix in ("f16", "f32"):
            dtype = dist._dtype(suffix)
            for n in (1, 7, 8, 9, 35, 255):
                for seed in range(32):
                    with self.subTest(suffix=suffix, n=n, seed=seed):
                        spec = dist.float_distance(_case(f"arm_jensenshannon_distance_{suffix}", seed=seed, n=n,
                                                         values="dominant"))
                        a, b = spec["arrays"]["pA"], spec["arrays"]["pB"]
                        np.testing.assert_array_equal(b, np.full(n, np.finfo(dtype).smallest_normal, dtype=dtype))
                        np.testing.assert_array_equal((a + b) / dtype(2), a / dtype(2))

    @needs_numpy
    def test_jensenshannon_f16_dominant_lower_bound(self):
        tiny = np.finfo(np.float16).smallest_normal
        low = np.float16(dist.F16_DOMINANT_LOW)
        every = np.arange(0, 0x7C00, dtype=np.uint16).view(np.float16)
        span = every[(every >= low) & (every <= np.float16(1.0))]
        self.assertEqual(span[0], low)
        np.testing.assert_array_equal((span + tiny) / np.float16(2), span / np.float16(2))
        below = np.nextafter(low, np.float16(0))
        self.assertNotEqual((below + tiny) / np.float16(2), below / np.float16(2))
        self.assertNotEqual((np.float16(0.0625) + tiny) / np.float16(2), np.float16(0.03125))

    @needs_numpy
    def test_dtw_cases(self):
        spec = dist.dtw_path(_case("arm_dtw_path_f32", rows=4, cols=7, values="unit"))
        self.assertEqual(spec["output_capacities"], {"pPath": 22})
        self.assertTrue(14 <= spec["outputs"]["pPath"] <= 20)

    @needs_numpy
    def test_invalid_parameters_are_refused(self):
        bad = [
            (dist.float_distance, _case("arm_cosine_distance_f32", n=0, values="unit")),
            (dist.float_distance, _case("arm_cosine_distance_f32", n=True, values="unit")),
            (dist.float_distance, _case("arm_cosine_distance_f32", n=4, values="prob")),
            (dist.float_distance, _case("arm_cosine_distance_f32", n=4, values="unit", order=2)),
            (dist.float_distance, _case("arm_jensenshannon_distance_f32", n=4, values="unit")),
            (dist.float_distance, _case("arm_minkowski_distance_f32", n=4, values="unit", order=0)),
            (dist.float_distance, _case("arm_braycurtis_distance_f64", n=4, values="unit")),
            (dist.float_distance, _case("arm_cosine_distance_q15", n=4, values="unit")),
            (dist.boolean_distance, _case("arm_cosine_distance", n=4, values="random")),
            (dist.boolean_distance, _case("arm_dice_distance", n=0, values="random")),
            (dist.boolean_distance, _case("arm_dice_distance", n=4, values="wide")),
            (dist.dtw_init_window, _case("arm_dtw_init_window_q7", rows=2, cols=2, window="sakoe", size=1)),
            (dist.dtw_init_window, _case("arm_dtw_init_window_q7", rows=3, cols=3, window="itakura", size=1)),
            (dist.dtw_init_window, _case("arm_dtw_init_window_q7", rows=3, cols=3, window="sakoe", size=1 << 31)),
            (dist.dtw_distance, _case("arm_dtw_distance_f32", rows=4, cols=7, window="sakoe", size=1,
                                      values="unit")),
            (dist.dtw_distance, _case("arm_dtw_distance_f32", rows=3, cols=3, window="none", size=0,
                                      values="edge")),
            (dist.dtw_path, _case("arm_dtw_path_f32", rows=2, cols=9, values="unit")),
            (dist.dtw_path, _case("arm_dtw_distance_f32", rows=3, cols=3, values="unit")),
        ]
        for build, case in bad:
            with self.subTest(entry=case.entry, values=case.values), self.assertRaises(ValueError):
                build(case)


if __name__ == "__main__":
    unittest.main()
