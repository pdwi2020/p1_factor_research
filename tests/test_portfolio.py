from __future__ import annotations

import pandas as pd
import pytest

from p1.portfolio import compute_turnover, long_short_weights, quintile_sort


def _signal_panel():
    date = pd.Timestamp("2021-01-01")
    index = pd.MultiIndex.from_product([[date], [f"T{i}" for i in range(10)]], names=["date", "ticker"])
    return pd.Series(range(10), index=index, name="signal")


def test_quintile_sort_5_buckets():
    quintiles = quintile_sort(_signal_panel(), n_quintiles=5)
    counts = quintiles["quintile"].value_counts().sort_index()
    assert counts.index.tolist() == [1, 2, 3, 4, 5]
    assert counts.tolist() == [2, 2, 2, 2, 2]


def test_long_short_equal_weight():
    weights = long_short_weights(quintile_sort(_signal_panel(), n_quintiles=5))
    longs = weights.loc[weights["weight"] > 0, "weight"]
    shorts = weights.loc[weights["weight"] < 0, "weight"]
    assert longs.nunique() == 1
    assert shorts.nunique() == 1
    assert longs.iloc[0] == pytest.approx(0.5)
    assert shorts.iloc[0] == pytest.approx(-0.5)


def test_turnover_bounds():
    weights_t = pd.Series({"A": 0.5, "B": -0.5})
    weights_t1 = pd.Series({"A": 0.0, "B": -0.5, "C": 0.5})
    turnover = compute_turnover(weights_t, weights_t1)
    assert 0.0 <= turnover <= 2.0


def test_weights_sum_zero():
    weights = long_short_weights(quintile_sort(_signal_panel(), n_quintiles=5))
    assert weights.groupby(level="date")["weight"].sum().iloc[0] == pytest.approx(0.0)
