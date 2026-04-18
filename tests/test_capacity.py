from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from p1.capacity import CAPACITY_COLUMNS, compute_implementation_shortfall, estimate_capacity


def _capacity_inputs(length: int = 24) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    dates = pd.bdate_range("2022-01-03", periods=length)
    alpha = pd.Series(np.linspace(0.015, 0.02, length), index=dates, name="alpha")
    turnover = pd.Series(np.linspace(80_000.0, 140_000.0, length), index=dates, name="turnover")
    adv = pd.Series(np.linspace(3_000_000.0, 5_000_000.0, length), index=dates, name="adv")
    price = pd.Series(np.linspace(20.0, 24.0, length), index=dates, name="price")
    return alpha, turnover, adv, price


def test_estimate_capacity_happy_path_writes_curve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = estimate_capacity(*_capacity_inputs(), n_aum_levels=8, max_aum=1e8)

    assert list(result.columns) == CAPACITY_COLUMNS
    assert len(result) == 8
    assert result["net_alpha"].le(result["gross_alpha"]).all()
    assert (tmp_path / "results" / "capacity_curve.png").exists()


def test_estimate_capacity_empty_input_returns_empty_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    empty = pd.Series(dtype=float)

    result = estimate_capacity(empty, empty, empty, empty)

    assert result.empty
    assert list(result.columns) == CAPACITY_COLUMNS
    assert not (tmp_path / "results" / "capacity_curve.png").exists()


def test_net_alpha_degrades_monotonically_with_aum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = estimate_capacity(*_capacity_inputs(), n_aum_levels=10, max_aum=1e9)

    assert result["aum"].is_monotonic_increasing
    assert result["net_alpha"].is_monotonic_decreasing
    assert result["degradation_pct"].is_monotonic_increasing


def test_break_even_point_is_finite_for_high_impact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = estimate_capacity(*_capacity_inputs(), impact_coef=10_000.0, n_aum_levels=12, max_aum=1e10)

    assert result["break_even_point"].notna().all()
    assert float(result["break_even_point"].iloc[0]) >= float(result["aum"].iloc[0])


def test_implementation_shortfall_uses_trade_decision_price() -> None:
    trades = pd.DataFrame(
        {
            "date": [pd.Timestamp("2022-01-03"), pd.Timestamp("2022-01-03")],
            "ticker": ["AAA", "BBB"],
            "shares": [100.0, 50.0],
            "side": ["buy", "sell"],
            "execution_price": [10.20, 19.60],
            "decision_price": [10.00, 20.00],
        }
    )

    shortfall = compute_implementation_shortfall(trades, pd.Series(dtype=float))

    assert shortfall == pytest.approx(40.0)


def test_implementation_shortfall_can_lookup_benchmark_from_price_panel() -> None:
    trades = pd.DataFrame(
        {
            "date": [pd.Timestamp("2022-01-03")],
            "ticker": ["AAA"],
            "shares": [100.0],
            "execution_price": [10.10],
        }
    )
    prices = pd.Series(
        [10.00],
        index=pd.MultiIndex.from_tuples([(pd.Timestamp("2022-01-03"), "AAA")], names=["date", "ticker"]),
        name="price",
    )

    shortfall = compute_implementation_shortfall(trades, prices)

    assert shortfall == pytest.approx(10.0)
