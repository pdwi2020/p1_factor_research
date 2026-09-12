from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from p1.momentum_signals import TRADING_DAYS_PER_YEAR, portfolio_returns


def corwin_schultz_half_spread(
    high: pd.DataFrame,
    low: pd.DataFrame,
    *,
    smoothing_days: int = 21,
) -> pd.DataFrame:
    """Estimate the trailing Corwin-Schultz proportional half-spread."""
    if smoothing_days < 1:
        raise ValueError("smoothing_days must be positive")
    valid = high.gt(0.0) & low.gt(0.0) & high.ge(low)
    high_clean = high.astype(float).where(valid)
    low_clean = low.astype(float).where(valid)
    high_low_squared = np.log(high_clean / low_clean).pow(2)
    beta = high_low_squared + high_low_squared.shift(1)
    two_day_high = high_clean.rolling(2, min_periods=2).max()
    two_day_low = low_clean.rolling(2, min_periods=2).min()
    gamma = np.log(two_day_high / two_day_low).pow(2)
    denominator = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (
        (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denominator
        - np.sqrt(gamma / denominator)
    ).clip(lower=0.0)
    spread = 2.0 * np.expm1(alpha) / (1.0 + np.exp(alpha))
    half_spread = spread / 2.0
    return half_spread.rolling(smoothing_days, min_periods=smoothing_days).mean()


def rolling_market_inputs(
    prices: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    volume_prices: pd.DataFrame | None = None,
    spread_window: int = 21,
    volatility_window: int = 20,
    adv_window: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return half-spread, daily volatility, and average dollar volume.

    ``volume_prices`` must share the split basis of ``volume``: split-adjusted
    closes times split-adjusted volume equal traded dollar volume on every date.
    """
    half_spread = corwin_schultz_half_spread(high, low, smoothing_days=spread_window)
    daily_volatility = prices.pct_change(fill_method=None).rolling(
        volatility_window,
        min_periods=volatility_window,
    ).std(ddof=1)
    dollar_volume = (volume_prices if volume_prices is not None else prices) * volume
    adv = dollar_volume.rolling(adv_window, min_periods=adv_window).mean()
    return half_spread, daily_volatility, adv


def _aligned_market_input(frame: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    return frame.reindex(index=weights.index, columns=weights.columns).ffill()


def _require_cost_inputs(trades: pd.DataFrame, **inputs: pd.DataFrame) -> None:
    traded = trades.gt(0.0)
    for name, frame in inputs.items():
        invalid_value = frame.lt(0.0) if name in {"half_spread", "daily_volatility"} else frame.le(0.0)
        missing = traded & (~np.isfinite(frame) | invalid_value)
        if missing.any().any():
            count = int(missing.sum().sum())
            raise ValueError(f"{name} invalid for {count} traded observations")


def daily_cost_coefficients(
    weights: pd.DataFrame,
    stock_returns: pd.DataFrame,
    half_spread: pd.DataFrame,
    daily_volatility: pd.DataFrame,
    adv: pd.DataFrame,
    traded_prices: pd.DataFrame,
    *,
    normal_borrow_rate: float = 0.005,
    hard_borrow_rate: float = 0.03,
    hard_adv_threshold: float = 10_000_000.0,
    hard_price_threshold: float = 10.0,
    borrow_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Build AUM-independent daily return and cost coefficients."""
    if normal_borrow_rate < 0.0 or hard_borrow_rate < 0.0 or borrow_multiplier < 0.0:
        raise ValueError("borrow rates and multiplier must be non-negative")
    returns = stock_returns.reindex(index=weights.index, columns=weights.columns)
    spread = _aligned_market_input(half_spread, weights)
    volatility = _aligned_market_input(daily_volatility, weights)
    average_dollar_volume = _aligned_market_input(adv, weights)
    price = _aligned_market_input(traded_prices, weights)

    previous = weights.shift(1).fillna(0.0)
    absolute_trades = weights.sub(previous).abs()
    _require_cost_inputs(
        absolute_trades,
        half_spread=spread,
        daily_volatility=volatility,
        adv=average_dollar_volume,
        price=price,
    )

    long_trades = weights.clip(lower=0.0).sub(previous.clip(lower=0.0)).abs()
    short_trades = (-weights.clip(upper=0.0)).sub(-previous.clip(upper=0.0)).abs()
    long_fraction = long_trades.divide(absolute_trades).where(absolute_trades.gt(0.0), 0.0)
    short_fraction = short_trades.divide(absolute_trades).where(absolute_trades.gt(0.0), 0.0)

    spread_by_name = absolute_trades * spread
    impact_coefficient_by_name = (
        absolute_trades
        * volatility
        * np.sqrt(absolute_trades.divide(average_dollar_volume))
    )
    hard_to_borrow = average_dollar_volume.lt(hard_adv_threshold) | price.lt(hard_price_threshold)
    annual_borrow = pd.DataFrame(
        np.where(hard_to_borrow, hard_borrow_rate, normal_borrow_rate),
        index=weights.index,
        columns=weights.columns,
    )
    borrow_by_name = (
        -weights.clip(upper=0.0) * annual_borrow * borrow_multiplier / TRADING_DAYS_PER_YEAR
    )

    output = pd.DataFrame(index=weights.index)
    output["gross_return"] = portfolio_returns(weights, returns)
    output["long_gross_return"] = portfolio_returns(weights.clip(lower=0.0), returns)
    output["short_gross_return"] = portfolio_returns(weights.clip(upper=0.0), returns)
    output["gross_exposure"] = weights.abs().sum(axis=1)
    output["turnover"] = 0.5 * absolute_trades.sum(axis=1)
    output["spread_cost"] = spread_by_name.sum(axis=1)
    output["long_spread_cost"] = (spread_by_name * long_fraction).sum(axis=1)
    output["short_spread_cost"] = (spread_by_name * short_fraction).sum(axis=1)
    output["impact_coefficient"] = impact_coefficient_by_name.sum(axis=1)
    output["long_impact_coefficient"] = (impact_coefficient_by_name * long_fraction).sum(axis=1)
    output["short_impact_coefficient"] = (impact_coefficient_by_name * short_fraction).sum(axis=1)
    output["borrow_cost"] = borrow_by_name.sum(axis=1)
    output["long_borrow_cost"] = 0.0
    output["short_borrow_cost"] = output["borrow_cost"]
    return output


def apply_costs(
    coefficients: pd.DataFrame,
    *,
    aum: float,
    spread_multiplier: float = 1.0,
    impact_coefficient: float = 1.0,
    borrow_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Apply spread, impact, and borrow costs at one AUM level."""
    if aum <= 0.0 or spread_multiplier < 0.0 or impact_coefficient < 0.0 or borrow_multiplier < 0.0:
        raise ValueError("aum must be positive and cost multipliers non-negative")
    output = coefficients.copy()
    root_aum = np.sqrt(aum)
    for leg in ("", "long_", "short_"):
        prefix = leg.removesuffix("_")
        prefix = f"{prefix}_" if prefix else ""
        impact_name = f"{prefix}impact_cost"
        output[f"{prefix}spread_cost"] *= spread_multiplier
        output[impact_name] = impact_coefficient * root_aum * output[f"{prefix}impact_coefficient"]
        output[f"{prefix}borrow_cost"] *= borrow_multiplier
        output[f"{prefix}net_return"] = (
            output[f"{prefix}gross_return"]
            - output[f"{prefix}spread_cost"]
            - output[impact_name]
            - output[f"{prefix}borrow_cost"]
        )
    return output


def annualized_sharpe(returns: pd.Series) -> float:
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2:
        return float("nan")
    volatility = float(clean.std(ddof=1))
    if volatility == 0.0:
        return float("nan")
    return float(clean.mean() / volatility * np.sqrt(TRADING_DAYS_PER_YEAR))


def capacity_curve(
    coefficients: pd.DataFrame,
    aum_grid: Iterable[float],
    *,
    impact_coefficient: float = 1.0,
) -> pd.DataFrame:
    """Evaluate portfolio and leg capacity over an AUM grid."""
    rows: list[dict[str, float | str]] = []
    for aum in aum_grid:
        evaluated = apply_costs(coefficients, aum=float(aum), impact_coefficient=impact_coefficient)
        for leg, prefix in (("portfolio", ""), ("long", "long_"), ("short", "short_")):
            net = evaluated[f"{prefix}net_return"]
            rows.append(
                {
                    "leg": leg,
                    "aum": float(aum),
                    "annualized_gross_return": float(evaluated[f"{prefix}gross_return"].mean() * TRADING_DAYS_PER_YEAR),
                    "annualized_net_return": float(net.mean() * TRADING_DAYS_PER_YEAR),
                    "net_sharpe": annualized_sharpe(net),
                    "annualized_spread_cost": float(evaluated[f"{prefix}spread_cost"].mean() * TRADING_DAYS_PER_YEAR),
                    "annualized_impact_cost": float(evaluated[f"{prefix}impact_cost"].mean() * TRADING_DAYS_PER_YEAR),
                    "annualized_borrow_cost": float(evaluated[f"{prefix}borrow_cost"].mean() * TRADING_DAYS_PER_YEAR),
                }
            )
    return pd.DataFrame(rows)


def bisect_crossing(
    function: Callable[[float], float],
    lower: float,
    upper: float,
    *,
    target: float = 0.0,
    relative_tolerance: float = 0.01,
    max_iterations: int = 100,
) -> float:
    """Locate a target crossing only within a supplied valid bracket."""
    if not 0.0 < lower < upper or relative_tolerance <= 0.0:
        raise ValueError("require 0 < lower < upper and positive tolerance")
    lower_value = function(lower) - target
    upper_value = function(upper) - target
    if not np.isfinite(lower_value) or not np.isfinite(upper_value):
        raise ValueError("bracket evaluations must be finite")
    if lower_value == 0.0:
        return float(lower)
    if upper_value == 0.0:
        return float(upper)
    if np.sign(lower_value) == np.sign(upper_value):
        raise ValueError("interval does not bracket a crossing")

    left, right = float(lower), float(upper)
    for _ in range(max_iterations):
        middle = float(np.sqrt(left * right))
        middle_value = function(middle) - target
        if not np.isfinite(middle_value):
            raise ValueError("function returned a non-finite value")
        if abs(right / left - 1.0) <= relative_tolerance:
            return middle
        if np.sign(middle_value) == np.sign(lower_value):
            left = middle
            lower_value = middle_value
        else:
            right = middle
    return float(np.sqrt(left * right))


def bracketed_capacity_thresholds(
    coefficients: pd.DataFrame,
    aum_grid: Iterable[float],
    *,
    reference_aum: float = 1_000_000.0,
    impact_coefficient: float = 1.0,
) -> pd.DataFrame:
    """Find break-even and half-reference-Sharpe capacity per leg."""
    grid = np.asarray(sorted(set(float(value) for value in aum_grid)), dtype=float)
    if len(grid) < 2 or np.any(grid <= 0.0):
        raise ValueError("aum_grid must contain at least two positive levels")
    reference = apply_costs(
        coefficients,
        aum=reference_aum,
        impact_coefficient=impact_coefficient,
    )
    rows: list[dict[str, float | str]] = []
    for leg, prefix in (("portfolio", ""), ("long", "long_"), ("short", "short_")):
        reference_sharpe = annualized_sharpe(reference[f"{prefix}net_return"])

        def annualized_net(aum: float) -> float:
            result = apply_costs(coefficients, aum=aum, impact_coefficient=impact_coefficient)
            return float(result[f"{prefix}net_return"].mean() * TRADING_DAYS_PER_YEAR)

        def net_sharpe(aum: float) -> float:
            result = apply_costs(coefficients, aum=aum, impact_coefficient=impact_coefficient)
            return annualized_sharpe(result[f"{prefix}net_return"])

        rows.append(
            {
                "leg": leg,
                "reference_aum": float(reference_aum),
                "reference_net_sharpe": reference_sharpe,
                "break_even_aum": _first_bracketed_crossing(grid, annualized_net, 0.0),
                "half_sharpe_aum": _first_bracketed_crossing(grid, net_sharpe, reference_sharpe / 2.0),
            }
        )
    return pd.DataFrame(rows)


def _first_bracketed_crossing(
    grid: np.ndarray,
    function: Callable[[float], float],
    target: float,
) -> float:
    values = np.asarray([function(float(aum)) - target for aum in grid], dtype=float)
    for lower, upper, lower_value, upper_value in zip(grid[:-1], grid[1:], values[:-1], values[1:], strict=True):
        if np.isfinite(lower_value) and lower_value == 0.0:
            return float(lower)
        if np.isfinite(lower_value) and np.isfinite(upper_value) and np.sign(lower_value) != np.sign(upper_value):
            return bisect_crossing(function, float(lower), float(upper), target=target)
    if np.isfinite(values[-1]) and values[-1] == 0.0:
        return float(grid[-1])
    return float("nan")


__all__ = [
    "annualized_sharpe",
    "apply_costs",
    "bisect_crossing",
    "bracketed_capacity_thresholds",
    "capacity_curve",
    "corwin_schultz_half_spread",
    "daily_cost_coefficients",
    "rolling_market_inputs",
]
