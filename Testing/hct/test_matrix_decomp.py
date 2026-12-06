import pathlib
import re
import unittest

import yaml

HERE = pathlib.Path(__file__).resolve().parent
LDLT = re.compile(r"mat_ldlt_f32_(\d+)x\1_(spd|indefinite|rankdef)")


def _overruns(n, kind):
    """Whether Helium arm_mat_ldlt_f32 updates rows past n for an input of this size and kind."""
    pivots = n // 2 if kind == "rankdef" else n
    return any((n - k - 1) % 4 for k in range(pivots) if n - k - 1 > 0)


class LdltF32Test(unittest.TestCase):
    def setUp(self):
        text = (HERE / "descriptors" / "MatrixFunctions" / "ldlt.yaml").read_text()
        self.names = [d["name"] for d in yaml.safe_load_all(text) if d and d["entry"] == "arm_mat_ldlt_f32"]

    def test_no_retained_case_overruns(self):
        self.assertTrue(self.names)
        for name in self.names:
            match = LDLT.fullmatch(name)
            self.assertIsNotNone(match, name)
            self.assertFalse(_overruns(int(match[1]), match[2]), name)

    def test_overrun_model(self):
        self.assertFalse(_overruns(1, "spd"))
        self.assertFalse(_overruns(1, "rankdef"))
        for n, kind in ((2, "rankdef"), (3, "rankdef"), (5, "rankdef"), (7, "rankdef"), (5, "spd"), (12, "indefinite")):
            self.assertTrue(_overruns(n, kind), (n, kind))


if __name__ == "__main__":
    unittest.main()
