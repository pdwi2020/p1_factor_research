from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


def raw_momentum_signal(
    prices: pd.DataFrame,
    *,
    lookback_days: int = 252,
    skip_days: int = 21,
) -> pd.DataFrame:
    """Return the price-only log return from t-lookback through t-skip."""
    if lookback_days <= 0 or skip_days < 0:
        raise ValueError("lookback_days must be positive and skip_days non-negative")
    safe = prices.astype(float).where(prices > 0.0)
    if lookback_days <= skip_days:
        raise ValueError("lookback_days must exceed skip_days")
    return np.log(safe.shift(skip_days) / safe.shift(lookback_days))


def _monthly_last(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    periods = frame.index.to_period("M")
    values = frame.groupby(periods, sort=True).last()
    observed_dates = pd.Series(frame.index, index=frame.index).groupby(periods, sort=True).max()
    values.index = pd.DatetimeIndex(observed_dates.to_numpy(), name=frame.index.name or "date")
    return values


def monthly_residual_momentum_signal(
    prices: pd.DataFrame,
    french_factors: pd.DataFrame,
    *,
    regression_months: int = 36,
    minimum_months: int = 24,
    residual_lookback_months: int = 11,
    residual_skip_months: int = 1,
) -> pd.DataFrame:
    """Estimate a lagged French-three-factor residual-momentum signal.

    Each monthly residual is a one-step out-of-sample estimate whose coefficients
    use only preceding months. The default signal at month t uses residuals t-11
    through t-1.
    """
    required = {"mkt_rf", "smb", "hml", "rf"}
    missing = required.difference(french_factors.columns)
    if missing:
        raise ValueError(f"French factors missing required columns: {sorted(missing)}")
    if regression_months < minimum_months or minimum_months < 1:
        raise ValueError("regression_months must be at least minimum_months >= 1")
    if residual_lookback_months < 2 or residual_skip_months < 1:
        raise ValueError("residual lookback must be at least two and skip at least one")

    monthly_prices = _monthly_last(prices.astype(float))
    if monthly_prices.empty:
        return monthly_prices
    periods = monthly_prices.index.to_period("M")
    factors = french_factors.copy()
    factors.index = pd.DatetimeIndex(factors.index).to_period("M")
    factors = factors.groupby(level=0, sort=True).last().reindex(periods)
    factors.index = monthly_prices.index

    stock_returns = monthly_prices.pct_change(fill_method=None)
    excess_returns = stock_returns.sub(factors["rf"], axis=0)
    design = np.column_stack(
        [
            np.ones(len(factors)),
            factors[["mkt_rf", "smb", "hml"]].to_numpy(dtype=float),
        ]
    )
    response = excess_returns.to_numpy(dtype=float)
    residuals = np.full_like(response, np.nan, dtype=float)

    for row in range(1, len(monthly_prices)):
        start = max(0, row - regression_months)
        x_history = design[start:row]
        y_history = response[start:row]
        factor_valid = np.isfinite(x_history).all(axis=1)
        valid = np.isfinite(y_history) & factor_valid[:, None]
        counts = valid.sum(axis=0)
        estimable = counts >= minimum_months
        current_factor_valid = bool(np.isfinite(design[row]).all())
        estimable &= current_factor_valid & np.isfinite(response[row])
        if not estimable.any():
            continue

        x_clean = np.where(factor_valid[:, None], x_history, 0.0)
        y_clean = np.where(valid, y_history, 0.0)
        xtx = np.einsum("ti,tj,tn->nij", x_clean, x_clean, valid, optimize=True)
        xty = np.einsum("ti,tn->ni", x_clean, y_clean, optimize=True)
        coefficients = np.einsum(
            "nij,nj->ni",
            np.linalg.pinv(xtx[estimable]),
            xty[estimable],
            optimize=True,
        )
        predictions = coefficients @ design[row]
        residuals[row, estimable] = response[row, estimable] - predictions

    residual_frame = pd.DataFrame(residuals, index=monthly_prices.index, columns=monthly_prices.columns)
    return aggregate_residual_momentum(
        residual_frame,
        lookback_months=residual_lookback_months,
        skip_months=residual_skip_months,
    )


def aggregate_residual_momentum(
    residuals: pd.DataFrame,
    *,
    lookback_months: int = 11,
    skip_months: int = 1,
) -> pd.DataFrame:
    """Aggregate monthly residuals with an explicit formation-month lag."""
    if lookback_months < 2 or skip_months < 1:
        raise ValueError("residual lookback must be at least two and skip at least one")
    lagged = residuals.shift(skip_months)
    rolling = lagged.rolling(lookback_months, min_periods=lookback_months)
    return rolling.sum().divide(rolling.std(ddof=1)).replace([np.inf, -np.inf], np.nan)


def align_monthly_signal(signal: pd.DataFrame, daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Carry a monthly signal forward from its observed formation date."""
    combined = signal.index.union(pd.DatetimeIndex(daily_index)).sort_values()
    return signal.reindex(combined).ffill().reindex(pd.DatetimeIndex(daily_index))


def rebalance_dates(index: pd.DatetimeIndex, frequency: Literal["monthly", "weekly"]) -> pd.DatetimeIndex:
    """Return the last observed trading date in each month or Friday-ending week."""
    dates = pd.DatetimeIndex(index).sort_values().unique()
    if frequency == "monthly":
        periods = dates.to_period("M")
    elif frequency == "weekly":
        periods = dates.to_period("W-FRI")
    else:
        raise ValueError("frequency must be 'monthly' or 'weekly'")
    selected = pd.Series(dates, index=dates).groupby(periods, sort=True).max()
    return pd.DatetimeIndex(selected.to_numpy(), name=index.name)


def capped_proportional_weights(
    values: pd.Series,
    *,
    total_weight: float,
    maximum_fraction: float,
) -> pd.Series:
    """Allocate positive values proportionally with a per-name cap."""
    clean = pd.to_numeric(values, errors="coerce")
    if clean.empty or clean.isna().any() or clean.le(0.0).any():
        raise ValueError("weighting values must be non-empty, finite, and positive")
    if total_weight <= 0.0 or not 0.0 < maximum_fraction <= 1.0:
        raise ValueError("total weight and maximum fraction must be positive")

    feasible_fraction = max(maximum_fraction, 1.0 / len(clean))
    cap = total_weight * feasible_fraction
    output = pd.Series(0.0, index=clean.index, dtype=float)
    remaining = clean.copy()
    remaining_weight = float(total_weight)
    while not remaining.empty:
        proposed = remaining_weight * remaining / remaining.sum()
        capped = proposed.gt(cap)
        if not capped.any():
            output.loc[remaining.index] = proposed
            break
        capped_names = proposed.index[capped]
        output.loc[capped_names] = cap
        remaining_weight -= cap * len(capped_names)
        remaining = remaining.drop(index=capped_names)
    return output


def build_decile_portfolio(
    signal: pd.DataFrame,
    eligibility: pd.DataFrame,
    *,
    frequency: Literal["monthly", "weekly"],
    value_weights: pd.DataFrame | None = None,
    maximum_name_weight: float | None = None,
) -> pd.DataFrame:
    """Form unit long and unit short decile legs, effective one day later."""
    dates = pd.DatetimeIndex(signal.index)
    columns = pd.Index(sorted(signal.columns.astype(str)))
    values = signal.copy()
    values.columns = values.columns.astype(str)
    values = values.reindex(index=dates, columns=columns)
    allowed = eligibility.copy()
    allowed.columns = allowed.columns.astype(str)
    allowed = allowed.reindex(index=dates, columns=columns).fillna(False).astype(bool)
    sizes = None
    if value_weights is not None:
        sizes = value_weights.copy()
        sizes.columns = sizes.columns.astype(str)
        sizes = sizes.reindex(index=dates, columns=columns)

    targets = pd.DataFrame(np.nan, index=dates, columns=columns, dtype=float)
    for date in rebalance_dates(dates, frequency):
        row = pd.Series(0.0, index=columns, dtype=float)
        valid = allowed.loc[date] & values.loc[date].notna()
        if sizes is not None:
            valid &= sizes.loc[date].notna() & sizes.loc[date].gt(0.0)
        ranked = values.loc[date, valid].sort_values(kind="mergesort")
        if len(ranked) >= 2:
            bucket_size = max(1, min(len(ranked) // 10, len(ranked) // 2))
            short_names = ranked.index[:bucket_size]
            long_names = ranked.index[-bucket_size:]
            if sizes is None:
                row.loc[short_names] = -1.0 / bucket_size
                row.loc[long_names] = 1.0 / bucket_size
            else:
                short_sizes = sizes.loc[date, short_names]
                long_sizes = sizes.loc[date, long_names]
                if maximum_name_weight is None:
                    row.loc[short_names] = -short_sizes / short_sizes.sum()
                    row.loc[long_names] = long_sizes / long_sizes.sum()
                else:
                    row.loc[short_names] = -capped_proportional_weights(
                        short_sizes,
                        total_weight=1.0,
                        maximum_fraction=maximum_name_weight,
                    )
                    row.loc[long_names] = capped_proportional_weights(
                        long_sizes,
                        total_weight=1.0,
                        maximum_fraction=maximum_name_weight,
                    )
        targets.loc[date] = row

    return targets.ffill().shift(1).fillna(0.0)


def portfolio_returns(weights: pd.DataFrame, stock_returns: pd.DataFrame) -> pd.Series:
    """Calculate daily gross returns for supplied effective weights."""
    returns = stock_returns.reindex(index=weights.index, columns=weights.columns)
    return (weights * returns).sum(axis=1, min_count=1).fillna(0.0).rename("gross_return")


def lagged_volatility_scale(
    unscaled_returns: pd.Series,
    *,
    target_volatility: float = 0.12,
    window: int = 126,
    cap: float = 2.0,
) -> pd.Series:
    """Compute a one-day-lagged ex-ante volatility multiplier."""
    if target_volatility <= 0.0 or window < 2 or cap <= 0.0:
        raise ValueError("target_volatility and cap must be positive and window at least two")
    realized = unscaled_returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    multiplier = target_volatility / realized.replace(0.0, np.nan)
    return multiplier.clip(upper=cap).shift(1).rename("volatility_scale")


__all__ = [
    "TRADING_DAYS_PER_YEAR",
    "aggregate_residual_momentum",
    "align_monthly_signal",
    "build_decile_portfolio",
    "capped_proportional_weights",
    "lagged_volatility_scale",
    "monthly_residual_momentum_signal",
    "portfolio_returns",
    "raw_momentum_signal",
    "rebalance_dates",
]
