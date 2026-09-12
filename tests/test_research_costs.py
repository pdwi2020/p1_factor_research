from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p1.research_costs import (
    apply_costs,
    bisect_crossing,
    corwin_schultz_half_spread,
    daily_cost_coefficients,
)


def _constant_inputs(index: pd.DatetimeIndex, columns: list[str]) -> dict[str, pd.DataFrame]:
    return {
        "stock_returns": pd.DataFrame(0.0, index=index, columns=columns),
        "half_spread": pd.DataFrame(0.001, index=index, columns=columns),
        "daily_volatility": pd.DataFrame(0.02, index=index, columns=columns),
        "adv": pd.DataFrame(20_000_000.0, index=index, columns=columns),
        "traded_prices": pd.DataFrame(20.0, index=index, columns=columns),
    }


def test_corwin_schultz_matches_hand_calculation() -> None:
    dates = pd.bdate_range("2024-01-02", periods=2)
    high = pd.DataFrame({"A": [10.0, 10.0]}, index=dates)
    low = pd.DataFrame({"A": [9.0, 9.0]}, index=dates)

    actual = corwin_schultz_half_spread(high, low, smoothing_days=1).iloc[1, 0]

    beta = 2.0 * np.log(10.0 / 9.0) ** 2
    gamma = np.log(10.0 / 9.0) ** 2
    denominator = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = max(0.0, (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denominator - np.sqrt(gamma / denominator))
    expected = (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    assert expected == pytest.approx(1.0 / 19.0)
    assert actual == pytest.approx(expected)


def test_square_root_impact_scales_with_aum() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    weights = pd.DataFrame({"A": [0.0, 1.0, 1.0], "B": [0.0, -1.0, -1.0]}, index=dates)
    coefficients = daily_cost_coefficients(weights, **_constant_inputs(dates, ["A", "B"]))

    base = apply_costs(coefficients, aum=10_000_000.0)
    quadrupled = apply_costs(coefficients, aum=40_000_000.0)

    assert quadrupled.loc[dates[1], "impact_cost"] == pytest.approx(2.0 * base.loc[dates[1], "impact_cost"])


def test_spread_multiplier_scales_spread_cost_only() -> None:
    dates = pd.bdate_range("2024-01-02", periods=3)
    weights = pd.DataFrame({"A": [0.0, 1.0, 1.0], "B": [0.0, -1.0, -1.0]}, index=dates)
    coefficients = daily_cost_coefficients(weights, **_constant_inputs(dates, ["A", "B"]))

    primary = apply_costs(coefficients, aum=10_000_000.0)
    halved = apply_costs(coefficients, aum=10_000_000.0, spread_multiplier=0.5)

    assert halved.loc[dates[1], "spread_cost"] == pytest.approx(0.5 * primary.loc[dates[1], "spread_cost"])
    assert halved.loc[dates[1], "impact_cost"] == pytest.approx(primary.loc[dates[1], "impact_cost"])
    assert halved.loc[dates[1], "borrow_cost"] == pytest.approx(primary.loc[dates[1], "borrow_cost"])


def test_market_inputs_use_traded_prices_for_dollar_volume() -> None:
    from p1.research_costs import rolling_market_inputs

    dates = pd.bdate_range("2024-01-02", periods=3)
    adjusted = pd.DataFrame({"A": [5.0, 5.0, 5.0]}, index=dates)
    traded = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=dates)
    high = adjusted * 1.01
    low = adjusted * 0.99
    volume = pd.DataFrame({"A": [1_000.0] * 3}, index=dates)

    _, _, adv = rolling_market_inputs(
        adjusted,
        high,
        low,
        volume,
        traded_prices=traded,
        spread_window=1,
        volatility_window=2,
        adv_window=2,
    )

    assert adv.iloc[-1, 0] == pytest.approx(100_000.0)


def test_borrow_tiers_apply_per_short_name() -> None:
    dates = pd.bdate_range("2024-01-02", periods=2)
    weights = pd.DataFrame({"LIQUID": [-0.5, -0.5], "SMALL": [-0.5, -0.5]}, index=dates)
    inputs = _constant_inputs(dates, ["LIQUID", "SMALL"])
    inputs["adv"].loc[:, "SMALL"] = 5_000_000.0

    coefficients = daily_cost_coefficients(weights, **inputs)

    expected = (0.5 * 0.005 + 0.5 * 0.03) / 252.0
    assert coefficients.loc[dates[-1], "borrow_cost"] == pytest.approx(expected)


def test_bisection_finds_crossing_inside_bracket() -> None:
    crossing = bisect_crossing(lambda value: 10.0 - np.sqrt(value), 25.0, 400.0)

    assert crossing == pytest.approx(100.0, rel=0.01)


def test_bisection_rejects_unbracketed_target() -> None:
    with pytest.raises(ValueError, match="does not bracket"):
        bisect_crossing(lambda value: value + 1.0, 1.0, 2.0)
