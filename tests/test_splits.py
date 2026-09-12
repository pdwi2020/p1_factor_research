from __future__ import annotations

import pandas as pd
import pytest

from p1.splits import add_raw_close, normalize_split_history, raw_close_from_splits


def test_raw_close_reverses_forward_and_reverse_splits() -> None:
    dates = pd.to_datetime(["2018-01-02", "2018-06-01", "2019-01-02", "2019-06-03", "2020-01-02"])
    close = pd.Series([25.0, 30.0, 32.0, 300.0, 310.0], index=dates)
    splits = pd.Series(
        [2.0, 0.1],
        index=pd.to_datetime(["2019-01-02", "2020-01-02"]),
    )

    raw = raw_close_from_splits(close, splits)

    assert raw.tolist() == pytest.approx([5.0, 6.0, 3.2, 30.0, 310.0])


def test_add_raw_close_uses_each_names_cached_history(tmp_path) -> None:
    pd.DataFrame({"date": ["2020-01-02"], "ratio": [2.0]}).to_csv(tmp_path / "A.csv", index=False)
    pd.DataFrame(columns=["date", "ratio"]).to_csv(tmp_path / "B.csv", index=False)
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-12-31", "2020-01-02"] * 2),
            "ticker": ["A", "A", "B", "B"],
            "close": [50.0, 51.0, 20.0, 21.0],
        }
    )

    enriched = add_raw_close(panel, tmp_path)

    actual = enriched.set_index(["ticker", "date"])["raw_close"]
    assert actual.loc[("A", pd.Timestamp("2019-12-31"))] == pytest.approx(100.0)
    assert actual.loc[("A", pd.Timestamp("2020-01-02"))] == pytest.approx(51.0)
    assert actual.loc[("B", pd.Timestamp("2019-12-31"))] == pytest.approx(20.0)


def test_normalize_split_history_combines_same_day_events() -> None:
    values = pd.Series(
        [2.0, 3.0],
        index=pd.to_datetime(["2020-01-02 14:30Z", "2020-01-02 15:30Z"]),
    )

    normalized = normalize_split_history(values)

    assert normalized.to_dict(orient="records") == [
        {"date": pd.Timestamp("2020-01-02"), "ratio": 6.0}
    ]
