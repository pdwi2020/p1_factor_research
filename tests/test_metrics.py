from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p1.metrics import information_coefficient, max_drawdown, sharpe_ratio


def _panel(values_by_date):
    rows = []
    for date, values in values_by_date.items():
        for idx, value in enumerate(values, start=1):
            rows.append({"date": pd.Timestamp(date), "ticker": f"T{idx}", "value": value})
    return pd.DataFrame(rows).set_index(["date", "ticker"])["value"]


def test_ic_perfect_rank():
    signals = _panel({"2021-01-01": [1, 2, 3, 4], "2021-01-08": [2, 4, 6, 8]})
    returns = _panel({"2021-01-01": [1, 2, 3, 4], "2021-01-08": [2, 4, 6, 8]})
    ic = information_coefficient(signals, returns)
    assert ic["rank_ic"] == pytest.approx(1.0)


def test_ic_zero_signal():
    signals = _panel({"2021-01-01": [1, 1, 1, 1]})
    returns = _panel({"2021-01-01": [0.1, -0.2, 0.3, 0.0]})
    ic = information_coefficient(signals, returns)
    assert ic["rank_ic"] == pytest.approx(0.0)
    assert ic["pearson_ic"] == pytest.approx(0.0)


def test_sharpe_simple():
    returns = pd.Series([0.01, 0.02, 0.03])
    expected = np.sqrt(52) * returns.mean() / returns.std()
    assert sharpe_ratio(returns, freq=52) == pytest.approx(expected)


def test_max_drawdown_flat():
    cumulative = pd.Series([1.0, 1.0, 1.0, 1.0])
    assert max_drawdown(cumulative) == pytest.approx(0.0)
