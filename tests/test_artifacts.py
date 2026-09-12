from __future__ import annotations

import json

import numpy as np
import pandas as pd

from p1.artifacts import write_csv, write_json


def test_published_serializers_limit_float_precision(tmp_path) -> None:
    csv_path = tmp_path / "values.csv"
    json_path = tmp_path / "values.json"
    frame = pd.DataFrame({"value": [1.234567890123, 0.0000001234567890123]})

    write_csv(frame, csv_path, index=False)
    write_json({"value": np.float64(1.234567890123), "missing": float("nan")}, json_path)

    assert csv_path.read_text() == "value\n1.23456789\n1.23456789e-07\n"
    assert json.loads(json_path.read_text()) == {"value": 1.23456789, "missing": None}


def test_published_serializers_are_byte_stable(tmp_path) -> None:
    path = tmp_path / "values.json"
    payload = {"value": 0.123456789012345, "nested": [np.float64(9.876543210987)]}

    write_json(payload, path)
    first = path.read_bytes()
    write_json(payload, path)

    assert path.read_bytes() == first
