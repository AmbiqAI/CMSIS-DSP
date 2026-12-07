import pathlib
import unittest

import yaml

HERE = pathlib.Path(__file__).resolve().parent
SQUARE = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12)
KINDS = ("spd", "indefinite", "rankdef")


class LdltTest(unittest.TestCase):
    def setUp(self):
        text = (HERE / "descriptors" / "MatrixFunctions" / "ldlt.yaml").read_text()
        self.docs = [d for d in yaml.safe_load_all(text) if d]

    def test_every_size_and_kind_is_generated(self):
        for suffix in ("f32", "f64"):
            names = [d["name"] for d in self.docs if d["entry"] == f"arm_mat_ldlt_{suffix}"]
            expected = [f"mat_ldlt_{suffix}_{n}x{n}_{kind}" for kind in KINDS for n in SQUARE]
            self.assertEqual(names, expected, suffix)

    def test_sizes_cover_every_row_remainder(self):
        # The Helium kernel updates the rows below each pivot in groups of four, then one at a time.
        for kind in KINDS:
            pivots = {n: n // 2 if kind == "rankdef" else n for n in SQUARE}
            remainders = {(n - k - 1) % 4 for n in SQUARE for k in range(pivots[n]) if n - k - 1 > 0}
            self.assertEqual(remainders, {0, 1, 2, 3}, kind)


if __name__ == "__main__":
    unittest.main()
