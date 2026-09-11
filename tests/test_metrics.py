from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p1.metrics import first_nonpositive_horizon, ic_decay, information_coefficient, max_drawdown, sharpe_ratio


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


def test_ic_decay_uses_cumulative_forward_returns() -> None:
    dates = pd.bdate_range("2021-01-04", periods=126)
    tickers = ["LOW", "MID", "HIGH"]
    signal_index = pd.MultiIndex.from_product([[dates[0]], tickers], names=["date", "ticker"])
    signals = pd.Series([1.0, 2.0, 3.0], index=signal_index)

    returns = pd.DataFrame(0.0, index=dates, columns=tickers)
    returns.iloc[0] = [0.01, 0.02, 0.03]
    returns.iloc[1:5] = [0.03, 0.02, 0.01]
    forward_returns = returns.stack(future_stack=True)
    forward_returns.index = forward_returns.index.set_names(["date", "ticker"])

    decay = ic_decay(signals, forward_returns)

    assert decay.index.tolist() == [1, 5, 21, 63, 126]
    assert decay.loc[1] == pytest.approx(1.0)
    assert decay.loc[5] == pytest.approx(-1.0)
    assert first_nonpositive_horizon(decay) == 5


def test_first_nonpositive_horizon_is_none_without_crossing() -> None:
    decay = pd.Series({1: 0.12, 5: 0.08, 21: 0.01})

    assert first_nonpositive_horizon(decay) is None
