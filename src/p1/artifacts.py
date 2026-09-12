from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


FLOAT_FORMAT = "%.10g"


def json_value(value: object) -> object:
    """Return JSON-compatible values with finite floats rounded deterministically."""
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return float(format(number, ".10g")) if np.isfinite(number) else None
    return value


def write_csv(
    frame: pd.DataFrame | pd.Series,
    path: Path,
    *,
    index: bool,
    index_label: str | None = None,
) -> None:
    """Write a published CSV using a stable ten-significant-digit format."""
    frame.to_csv(path, index=index, index_label=index_label, float_format=FLOAT_FORMAT)


def write_json(payload: object, path: Path) -> None:
    """Write published JSON after deterministic float rounding."""
    path.write_text(json.dumps(json_value(payload), indent=2) + "\n")


__all__ = ["FLOAT_FORMAT", "json_value", "write_csv", "write_json"]
