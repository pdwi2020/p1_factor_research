from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p1.optimizer import almgren_chriss_trajectory, cost_decomposition
from p1.portfolio import rebalance_with_execution_costs


def _inventory_path(trajectory: np.ndarray) -> np.ndarray:
    total = abs(float(trajectory.sum()))
    executed = np.cumsum(np.abs(trajectory))
    return total - executed


def _weight_panel() -> pd.Series:
    dates = pd.to_datetime(["2021-01-01", "2021-01-08"])
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "ticker"])
    return pd.Series([0.5, -0.5, 0.0, 0.0], index=index, name="weight")


def _return_panel() -> pd.Series:
    dates = pd.to_datetime(["2021-01-01", "2021-01-08"])
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "ticker"])
    return pd.Series([0.0, 0.0, 0.02, -0.01], index=index, name="forward_return")


def test_almgren_chriss_buy_trajectory_is_front_loaded() -> None:
    trajectory = almgren_chriss_trajectory(
        target_shares=100_000.0,
        adv=2_000_000.0,
        sigma_daily=0.02,
        risk_aversion=1e-4,
        horizon_days=5,
        n_slices=10,
    )

    assert trajectory.sum() == pytest.approx(100_000.0)
    assert np.all(trajectory > 0.0)
    assert np.all(np.diff(trajectory) < 0.0)
    assert np.all(np.diff(_inventory_path(trajectory)) < 0.0)


def test_almgren_chriss_sell_trajectory_is_front_loaded() -> None:
    trajectory = almgren_chriss_trajectory(
        target_shares=-80_000.0,
        adv=1_500_000.0,
        sigma_daily=0.03,
        risk_aversion=2e-4,
        horizon_days=4,
        n_slices=8,
    )

    assert trajectory.sum() == pytest.approx(-80_000.0)
    assert np.all(trajectory < 0.0)
    assert np.all(np.diff(np.abs(trajectory)) < 0.0)
    assert np.all(np.diff(_inventory_path(trajectory)) < 0.0)


def test_zero_target_yields_zero_trajectory_and_cost() -> None:
    trajectory = almgren_chriss_trajectory(
        target_shares=0.0,
        adv=1_000_000.0,
        sigma_daily=0.02,
        n_slices=6,
    )
    market_impact, volatility_cost, total_cost = cost_decomposition(
        trajectory=trajectory,
        adv=1_000_000.0,
        sigma_daily=0.02,
        horizon_days=6,
    )

    assert np.allclose(trajectory, 0.0)
    assert market_impact == pytest.approx(0.0)
    assert volatility_cost == pytest.approx(0.0)
    assert total_cost == pytest.approx(0.0)


def test_cost_decomposition_is_additive_and_positive() -> None:
    trajectory = almgren_chriss_trajectory(
        target_shares=50_000.0,
        adv=1_200_000.0,
        sigma_daily=0.025,
        risk_aversion=1e-4,
        horizon_days=5,
        n_slices=10,
    )
    market_impact, volatility_cost, total_cost = cost_decomposition(
        trajectory=trajectory,
        adv=1_200_000.0,
        sigma_daily=0.025,
        risk_aversion=1e-4,
        horizon_days=5,
    )

    assert market_impact > 0.0
    assert volatility_cost > 0.0
    assert total_cost == pytest.approx(market_impact + volatility_cost)


def test_invalid_adv_raises_value_error() -> None:
    with pytest.raises(ValueError):
        almgren_chriss_trajectory(
            target_shares=10_000.0,
            adv=0.0,
            sigma_daily=0.02,
        )


def test_rebalance_with_execution_costs_reduces_pnl() -> None:
    adv = pd.Series({"AAA": 2_000_000.0, "BBB": 1_500_000.0}, name="adv")
    sigma = pd.Series({"AAA": 0.02, "BBB": 0.025}, name="sigma_daily")

    backtest = rebalance_with_execution_costs(
        weights=_weight_panel(),
        returns=_return_panel(),
        adv=adv,
        sigma_daily=sigma,
        capital_base=500_000.0,
        risk_aversion=1e-4,
        horizon_days=5,
        n_slices=10,
        borrow_cost_annual_bps=0.0,
    )

    assert set(backtest.columns) == {
        "gross_return",
        "turnover",
        "execution_cost",
        "borrow_cost",
        "net_return",
        "cum_return",
    }
    assert backtest.loc[pd.Timestamp("2021-01-01"), "execution_cost"] > 0.0
    assert backtest.loc[pd.Timestamp("2021-01-08"), "execution_cost"] > 0.0
    assert (backtest["net_return"] <= backtest["gross_return"]).all()
    assert backtest.loc[pd.Timestamp("2021-01-08"), "turnover"] == pytest.approx(0.5)
