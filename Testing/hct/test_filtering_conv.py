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
DESCRIPTORS = HERE / "descriptors" / "FilteringFunctions"
LATE_WINDOW_VARIANTS = ("f32", "q7", "q15", "q31", "fast_q15", "fast_q31")
PARTIAL = re.compile(r"conv_partial_(?P<variant>\w+?)_a(?P<a>\d+)_b(?P<b>\d+)_(?P<window>start|middle|end|past_end)"
                     r"(?:_(?:unit|wide|full|edges))?")


def _docs(stem):
    return [d for d in yaml.safe_load_all((DESCRIPTORS / f"{stem}.yaml").read_text()) if d]


def _first_index(a, b, window):
    full = a + b - 1
    return {"start": 0, "middle": full // 3, "end": full - min(2, full), "past_end": full - 1}[window]


def _reads_past_longer_input(a, b, window):
    """Whether the window starts past the longer input (firstIndex > max(a, b), srcBLen > 1), where the DSP path's
    last stage once started at firstIndex - (srcBLen - 1) but still performed srcBLen - 1 MACs."""
    return min(a, b) > 1 and _first_index(a, b, window) > max(a, b)


def _load(name):
    pack = types.ModuleType("helia_core_tester.pack")
    pack.CaseSpec = lambda **kwargs: kwargs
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


class CommittedDescriptorsTest(unittest.TestCase):
    def test_late_windows_are_kept(self):
        names = [d["name"] for d in _docs("conv_partial")]
        self.assertTrue(names)
        late = set()
        for name in names:
            match = PARTIAL.fullmatch(name)
            self.assertIsNotNone(match, name)
            if (match["variant"] in LATE_WINDOW_VARIANTS and match["window"] != "past_end"
                    and _reads_past_longer_input(int(match["a"]), int(match["b"]), match["window"])):
                late.add((match["variant"], int(match["a"]), int(match["b"])))
        self.assertEqual(late, {(v, a, b) for v in LATE_WINDOW_VARIANTS for a, b in ((5, 5), (17, 9), (9, 17))})

    def test_late_window_model(self):
        for a, b in ((5, 5), (17, 9), (9, 17)):
            self.assertTrue(_reads_past_longer_input(a, b, "end"), (a, b))
        for a, b, window in ((1, 1, "end"), (6, 1, "end"), (17, 9, "middle"), (9, 17, "middle"), (9, 17, "start")):
            self.assertFalse(_reads_past_longer_input(a, b, window), (a, b, window))

    def test_correlations_keep_unequal_lengths_for_every_variant(self):
        pairs = {}
        for doc in _docs("correlate"):
            pairs.setdefault(doc["entry"], set()).add((doc["params"]["a"], doc["params"]["b"]))
        self.assertEqual(len(pairs), 10)
        for entry, seen in pairs.items():
            self.assertTrue(any(a < b for a, b in seen) and any(a > b for a, b in seen), entry)


@unittest.skipIf(np is None, "needs numpy")
class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load("filtering_conv")
        functions = json.loads((HERE / "kernel_contracts.json").read_text())["functions"]
        cls.contracts = types.SimpleNamespace(functions={f["name"]: f for f in functions})

    def test_descriptors_match_committed_files(self):
        files = self.module.descriptors(self.contracts)
        self.assertEqual(set(files), {f"FilteringFunctions/{s}.yaml" for s in ("conv", "conv_partial", "correlate")})
        for path, docs in files.items():
            text = "---\n".join(yaml.safe_dump(d, sort_keys=False, default_flow_style=False, allow_unicode=True)
                                for d in docs)
            self.assertEqual(text, (HERE / "descriptors" / path).read_text(), path)
            self.assertEqual(len(docs), len({d["name"] for d in docs}), path)

    def test_late_window_cases_build(self):
        module = self.module
        seen = built = 0
        for variant in LATE_WINDOW_VARIANTS:
            kinds = module.FLOAT_KINDS if variant == "f32" else module.FIXED_KINDS
            for a, b in module.PARTIAL_PAIRS:
                for kind in kinds:
                    name = f"conv_partial_{variant}_a{a}_b{b}_end_{kind}"
                    if not _reads_past_longer_input(a, b, "end"):
                        continue
                    seen += 1
                    if name in module.EXCLUDED:
                        self.assertIn("SMLALD", module.EXCLUDED[name], name)
                        continue
                    case = types.SimpleNamespace(name=name, entry=f"arm_conv_partial_{variant}",
                                                 values={"a": a, "b": b, "window": "end", "values": kind},
                                                 rng=np.random.default_rng(0))
                    spec = module.conv_partial(case)
                    self.assertGreater(spec["scalars"]["firstIndex"], max(a, b), name)
                    built += 1
        self.assertEqual(seen, 36)
        self.assertGreaterEqual(built, 35)

    def test_window_scalars_follow_the_model(self):
        for a, b in self.module.PARTIAL_PAIRS:
            for window in self.module.WINDOWS:
                case = types.SimpleNamespace(name="case", entry="arm_conv_partial_opt_q15",
                                             values={"a": a, "b": b, "window": window, "values": "full"},
                                             rng=np.random.default_rng(0))
                spec = self.module.conv_partial(case)
                self.assertEqual(spec["scalars"]["firstIndex"], _first_index(a, b, window))

    def test_unequal_correlation_builds_for_every_variant(self):
        for variant in self.module.CORRELATE:
            kind = "unit" if variant in self.module.FLOATS else "full"
            case = types.SimpleNamespace(name="case", entry=f"arm_correlate_{variant}",
                                         values={"a": 3, "b": 7, "values": kind}, rng=np.random.default_rng(0))
            spec = self.module.correlate(case)
            self.assertEqual(spec["output_count"], 13, variant)

    def test_rejects_bad_parameters(self):
        for values in ({"a": 0, "b": 3, "values": "full"}, {"a": True, "b": 3, "values": "full"},
                       {"a": 3, "b": 4097, "values": "full"}, {"a": 3, "b": 3, "values": "unit"}):
            case = types.SimpleNamespace(name="case", entry="arm_correlate_q15", values=values,
                                         rng=np.random.default_rng(0))
            with self.assertRaises(ValueError):
                self.module.correlate(case)
        case = types.SimpleNamespace(name="case", entry="arm_correlate_q15", values={"a": 3, "b": 3, "values": "full"},
                                     rng=np.random.default_rng(0))
        for entry in ("arm_correlate_f16", "arm_conv_q15"):
            case.entry = entry
            with self.assertRaises(ValueError):
                self.module.correlate(case)


if __name__ == "__main__":
    unittest.main()
