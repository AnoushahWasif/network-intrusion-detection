import json
import math

import numpy as np

from nids.report import finite, write


def test_nan_and_infinity_become_null_at_any_depth():
    got = finite({"a": math.nan, "b": [1.0, math.inf, {"c": -math.inf}], "d": (2, math.nan)})
    assert got == {"a": None, "b": [1.0, None, {"c": None}], "d": [2, None]}


def test_ordinary_values_pass_through():
    assert finite({"n": 3, "s": "Normal", "t": True, "x": 0.5, "z": None}) == {
        "n": 3, "s": "Normal", "t": True, "x": 0.5, "z": None
    }  # fmt: skip


def test_numpy_floats_are_checked_too():
    assert finite([np.float64("nan"), np.float64(0.25)]) == [None, 0.25]


def test_write_creates_folders_and_strict_json(tmp_path):
    out = tmp_path / "a" / "b" / "r.json"
    write([{"recall": math.nan}], out)
    assert json.loads(out.read_text(), parse_constant=lambda c: 1 / 0) == [{"recall": None}]
