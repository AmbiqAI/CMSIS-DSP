import collections
import importlib.util
import json
import pathlib
import types
import unittest

import yaml

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("controller_clarke_park", HERE / "controller_clarke_park.py")
pack = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pack)


class ControllerClarkeParkTest(unittest.TestCase):
    def test_descriptors_match_contracts_and_committed_file(self):
        functions = json.loads((HERE / "kernel_contracts.json").read_text())["functions"]
        contracts = types.SimpleNamespace(functions={f["name"]: f for f in functions})
        files = pack.descriptors(contracts)
        path = "ControllerFunctions/clarke_park.yaml"
        docs = files[path]
        text = "---\n".join(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False, allow_unicode=True)
                            for doc in docs)
        self.assertEqual(text, (HERE / "descriptors" / path).read_text())
        self.assertEqual(len(docs), len({doc["name"] for doc in docs}))
        counts = collections.Counter(doc["entry"] for doc in docs)
        self.assertEqual(set(counts), {f"arm_{op}_{suffix}" for op in pack.OPS for suffix in ("f32", "q31")})
        self.assertEqual(pack.descriptors(types.SimpleNamespace(functions={})), {})

    def test_clarke_wrap_and_saturation_neighbours(self):
        pairs = set(pack._q31_pairs("clarke"))
        a, b = 0x24F34E8B, 0x49E69D16
        wrap = pack._first(lambda x: x * b >> 30 > pack.MAX, 0, pack.MAX)
        self.assertTrue(all((0, x) in pairs for x in pack._near(wrap)))
        for fixed, sign in ((pack.MAX, 1), (pack.MIN, -1)):
            raw = lambda x: (fixed * a >> 30) + (sign * x * b >> 30)
            bound = pack.MAX if sign > 0 else -pack.MIN
            edge = pack._first(lambda x: sign * raw(x) > bound, 0, wrap - 1)
            self.assertLessEqual(sign * raw(edge - 1), bound)
            self.assertGreater(sign * raw(edge), bound)
            self.assertTrue(all((fixed, sign * x) in pairs for x in pack._near(edge)))

    def test_inverse_clarke_saturation_neighbours(self):
        pairs = set(pack._q31_pairs("inv_clarke"))
        for fixed, sign in ((pack.MAX, 1), (pack.MIN, -1)):
            raw = lambda x: (fixed * 0x6ED9EBA1 >> 31) - (-sign * x * 0x40000000 >> 31)
            bound = pack.MAX if sign > 0 else -pack.MIN
            edge = pack._first(lambda x: sign * raw(x) > bound, 0, pack.MAX)
            self.assertLessEqual(sign * raw(edge - 1), bound)
            self.assertGreater(sign * raw(edge), bound)
            self.assertTrue(all((-sign * x, fixed) in pairs for x in pack._near(edge)))

    def test_park_saturation_and_wrapping_cases(self):
        for op in ("park", "inv_park"):
            quads = set(pack._q31_quads(op))
            for quad in ((pack.MIN, 0, 0, pack.MIN), (0, pack.MIN, pack.MIN, 0),
                         (pack.MIN, 0, pack.MIN, 0), (0, pack.MIN, 0, pack.MIN)):
                self.assertIn(quad, quads)
            for a in (1 << 30, -(1 << 30)):
                for sign in (-1, 1):
                    for add in (False, True):
                        result_sign = -sign if op == "inv_park" and not add else sign
                        bound = pack.MAX if result_sign > 0 else -pack.MIN
                        def raw(x):
                            p, q = a * pack.MAX >> 31, sign * x * pack.MAX >> 31
                            return p + q if add else (q - p if op == "park" else p - q)
                        if result_sign * raw(pack.MAX) <= bound:
                            continue
                        edge = pack._first(lambda x: result_sign * raw(x) > bound, 0, pack.MAX)
                        self.assertLessEqual(result_sign * raw(edge - 1), bound)
                        self.assertGreater(result_sign * raw(edge), bound)
                        self.assertTrue(all((a, sign * x, pack.MAX, pack.MAX) in quads for x in pack._near(edge)))


if __name__ == "__main__":
    unittest.main()
