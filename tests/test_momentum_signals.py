from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p1.momentum_signals import (
    aggregate_residual_momentum,
    align_monthly_signal,
    build_decile_portfolio,
    capped_proportional_weights,
    lagged_volatility_scale,
    monthly_residual_momentum_signal,
    raw_momentum_signal,
    rebalance_dates,
)


def test_raw_momentum_uses_only_lagged_prices() -> None:
    dates = pd.bdate_range("2023-01-02", periods=300)
    prices = pd.DataFrame({"A": np.exp(np.arange(300) / 1000.0)}, index=dates)

    signal = raw_momentum_signal(prices)

    expected = np.log(prices.iloc[-22, 0] / prices.iloc[-253, 0])
    assert np.isclose(signal.iloc[-1, 0], expected)
    changed = prices.copy()
    changed.iloc[-21:, 0] *= 10.0
    pd.testing.assert_series_equal(signal.iloc[-1], raw_momentum_signal(changed).iloc[-1])


def test_residual_momentum_does_not_change_past_signals() -> None:
    dates = pd.date_range("2010-01-31", periods=60, freq="ME")
    market = np.sin(np.arange(60) / 7.0) / 50.0
    factors = pd.DataFrame(
        {
            "mkt_rf": market,
            "smb": np.cos(np.arange(60) / 9.0) / 100.0,
            "hml": np.sin(np.arange(60) / 11.0) / 100.0,
            "rf": 0.0001,
        },
        index=dates,
    )
    returns = np.column_stack(
        [
            0.0001 + 1.1 * market + np.sin(np.arange(60) / 3.0) / 200.0,
            0.0001 + 0.8 * market + np.cos(np.arange(60) / 4.0) / 250.0,
        ]
    )
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + returns, axis=0), index=dates, columns=["A", "B"])

    original = monthly_residual_momentum_signal(prices, factors)
    changed_prices = prices.copy()
    changed_factors = factors.copy()
    changed_prices.iloc[-3:] *= 1.5
    changed_factors.iloc[-3:, :3] += 0.2
    changed = monthly_residual_momentum_signal(changed_prices, changed_factors)

    pd.testing.assert_frame_equal(original.iloc[:-3], changed.iloc[:-3])
    assert original.iloc[:35].isna().all().all()
    assert original.iloc[-1].notna().all()


def test_raw_and_residual_single_month_effect_share_formation_dates() -> None:
    dates = pd.date_range("2016-01-31", "2020-12-31", freq="ME")
    baseline_returns = pd.Series(0.001 + 0.0001 * np.sin(np.arange(len(dates))), index=dates)
    changed_returns = baseline_returns.copy()
    changed_returns.loc["2018-06-30"] += 0.10
    baseline_prices = pd.DataFrame({"A": 100.0 * (1.0 + baseline_returns).cumprod()})
    changed_prices = pd.DataFrame({"A": 100.0 * (1.0 + changed_returns).cumprod()})
    raw_baseline = raw_momentum_signal(baseline_prices, lookback_days=12, skip_days=1)
    raw_changed = raw_momentum_signal(changed_prices, lookback_days=12, skip_days=1)

    baseline_residuals = pd.DataFrame(
        {"A": 0.001 + 0.0001 * np.cos(np.arange(len(dates)))},
        index=dates,
    )
    changed_residuals = baseline_residuals.copy()
    changed_residuals.loc["2018-06-30", "A"] += 0.10
    residual_baseline = aggregate_residual_momentum(baseline_residuals)
    residual_changed = aggregate_residual_momentum(changed_residuals)

    tolerance = 1e-8
    raw_dates = raw_changed.index[(raw_changed["A"] - raw_baseline["A"]).abs().gt(tolerance)]
    residual_dates = residual_changed.index[
        (residual_changed["A"] - residual_baseline["A"]).abs().gt(tolerance)
    ]
    expected = pd.date_range("2018-07-31", "2019-05-31", freq="ME")
    assert raw_dates.tolist() == expected.tolist()
    assert residual_dates.tolist() == expected.tolist()


def test_monthly_signal_alignment_starts_on_observed_date() -> None:
    daily = pd.bdate_range("2024-01-02", "2024-02-05")
    monthly = pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex([pd.Timestamp("2024-01-31")]))

    aligned = align_monthly_signal(monthly, daily)

    assert aligned.loc[:"2024-01-30", "A"].isna().all()
    assert aligned.loc["2024-01-31":, "A"].eq(1.0).all()


def test_decile_weights_are_eligible_unit_legs_and_lagged() -> None:
    dates = pd.bdate_range("2024-01-01", "2024-02-05")
    tickers = [f"T{i:02d}" for i in range(20)]
    signal = pd.DataFrame(np.tile(np.arange(20), (len(dates), 1)), index=dates, columns=tickers)
    eligibility = pd.DataFrame(True, index=dates, columns=tickers)
    eligibility.loc[:, "T19"] = False
    january_end = pd.Timestamp("2024-01-31")

    weights = build_decile_portfolio(signal, eligibility, frequency="monthly")

    assert weights.loc[january_end].abs().sum() == 0.0
    effective = weights.loc[pd.Timestamp("2024-02-01")]
    assert np.isclose(effective.clip(lower=0.0).sum(), 1.0)
    assert np.isclose(-effective.clip(upper=0.0).sum(), 1.0)
    assert effective["T19"] == 0.0
    assert effective["T18"] == 1.0
    assert effective["T00"] == -1.0


def test_capped_proportional_weights_limit_concentration() -> None:
    values = pd.Series([1_000_000.0] + [1.0] * 24)

    weights = capped_proportional_weights(
        values,
        total_weight=1.0,
        maximum_fraction=0.05,
    )

    assert weights.sum() == pytest.approx(1.0)
    assert weights.max() <= 0.05 + 1e-12


def test_weekly_rebalance_uses_last_observed_day() -> None:
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-08", "2024-01-09"])

    selected = rebalance_dates(dates, "weekly")

    assert list(selected) == [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-09")]


def test_volatility_multiplier_is_capped_and_lagged() -> None:
    returns = pd.Series([0.01, -0.01, 0.02, -0.02, 0.01], index=pd.bdate_range("2024-01-02", periods=5))

    scale = lagged_volatility_scale(returns, target_volatility=0.12, window=3, cap=2.0)
    realized = returns.iloc[:3].std(ddof=1) * np.sqrt(252.0)

    assert scale.iloc[:3].isna().all()
    assert np.isclose(scale.iloc[3], min(2.0, 0.12 / realized))
    changed = returns.copy()
    changed.iloc[3] = 0.9
    assert lagged_volatility_scale(changed, target_volatility=0.12, window=3, cap=2.0).iloc[3] == scale.iloc[3]
