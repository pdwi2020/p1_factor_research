from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .optimizer import almgren_chriss_trajectory, cost_decomposition


def _signal_series(signals: pd.DataFrame | pd.Series) -> pd.Series:
    if isinstance(signals, pd.DataFrame):
        if "signal" in signals.columns:
            series = signals["signal"]
        elif signals.shape[1] == 1:
            series = signals.iloc[:, 0]
        else:
            series = signals.mean(axis=1)
    else:
        series = signals

    if not isinstance(series.index, pd.MultiIndex):
        raise ValueError("Signals must use a MultiIndex indexed by ['date', 'ticker'].")
    series.index = series.index.set_names(["date", "ticker"])
    return series.sort_index()


def quintile_sort(signals: pd.DataFrame | pd.Series, n_quintiles: int = 5) -> pd.DataFrame:
    signal = _signal_series(signals)

    def _assign(group: pd.Series) -> pd.Series:
        valid = group.dropna()
        output = pd.Series(pd.NA, index=group.index, dtype="Int64")
        if valid.empty:
            return output
        ranked = valid.rank(method="first", pct=True)
        buckets = np.ceil(ranked * n_quintiles).clip(1, n_quintiles).astype(int)
        output.loc[valid.index] = buckets
        return output

    quintiles = signal.groupby(level="date", group_keys=False).apply(_assign).rename("quintile")
    return quintiles.to_frame()


def long_short_weights(quintiles: pd.DataFrame | pd.Series) -> pd.DataFrame:
    quintile_series = quintiles["quintile"] if isinstance(quintiles, pd.DataFrame) else quintiles
    quintile_series.index = quintile_series.index.set_names(["date", "ticker"])

    def _weights(group: pd.Series) -> pd.Series:
        output = pd.Series(0.0, index=group.index, dtype=float)
        valid = group.dropna()
        if valid.empty:
            return output
        top_bucket = int(valid.max())
        longs = valid[valid == top_bucket].index
        shorts = valid[valid == 1].index
        if len(longs) > 0:
            output.loc[longs] = 1.0 / len(longs)
        if len(shorts) > 0:
            output.loc[shorts] = -1.0 / len(shorts)
        return output

    weights = quintile_series.groupby(level="date", group_keys=False).apply(_weights).rename("weight")
    return weights.to_frame()


def compute_turnover(weights_t: pd.Series, weights_t1: pd.Series) -> float:
    lhs = weights_t.astype(float)
    rhs = weights_t1.astype(float)
    union_index = lhs.index.union(rhs.index)
    lhs = lhs.reindex(union_index).fillna(0.0)
    rhs = rhs.reindex(union_index).fillna(0.0)
    return float(0.5 * np.abs(rhs - lhs).sum())


def _panel_series(data: pd.DataFrame | pd.Series, preferred: str | None = None, name: str = "value") -> pd.Series:
    if isinstance(data, pd.Series):
        series = data
    else:
        if preferred and preferred in data.columns:
            series = data[preferred]
        elif data.shape[1] == 1:
            series = data.iloc[:, 0]
        else:
            raise ValueError("Expected a Series or single-column DataFrame.")
    if not isinstance(series.index, pd.MultiIndex):
        raise ValueError("Expected a MultiIndex indexed by ['date', 'ticker'].")
    series.index = series.index.set_names(["date", "ticker"])
    return series.sort_index().rename(name)


def _wide_input(
    data: float | pd.DataFrame | pd.Series,
    *,
    dates: pd.Index,
    tickers: pd.Index,
    preferred: str | None,
    name: str,
) -> pd.DataFrame:
    if np.isscalar(data):
        return pd.DataFrame(float(data), index=dates, columns=tickers, dtype=float)

    if isinstance(data, pd.Series) and not isinstance(data.index, pd.MultiIndex):
        wide = pd.DataFrame([data.reindex(tickers).astype(float).to_numpy()] * len(dates), index=dates, columns=tickers)
        return wide.ffill().bfill()

    if isinstance(data, pd.DataFrame) and not isinstance(data.index, pd.MultiIndex):
        wide = data.copy()
        if preferred and preferred in wide.columns and list(wide.columns) != [preferred]:
            wide = wide[[preferred]]
        if wide.shape[1] == 1:
            column = wide.columns[0]
            expanded = pd.DataFrame(
                [wide[column].reindex(dates).ffill().bfill().to_numpy()] * len(tickers),
                index=tickers,
            ).T
            expanded.index = dates
            expanded.columns = tickers
            return expanded
        return wide.reindex(index=dates, columns=tickers).ffill().bfill().astype(float)

    series = _panel_series(data, preferred=preferred, name=name)
    wide = series.unstack("ticker").reindex(index=dates, columns=tickers)
    return wide.ffill().bfill().astype(float)


def rebalance_with_execution_costs(
    weights: pd.DataFrame | pd.Series,
    returns: pd.DataFrame | pd.Series,
    adv: float | pd.DataFrame | pd.Series,
    sigma_daily: float | pd.DataFrame | pd.Series,
    *,
    capital_base: float = 1_000_000.0,
    volatility_scale: float = 1.0,
    temp_impact_coef: float = 1.0,
    perm_impact_coef: float = 0.1,
    risk_aversion: float = 1e-6,
    horizon_days: int = 10,
    n_slices: int = 20,
    borrow_cost_annual_bps: float = 0.0,
    freq: int = 52,
) -> pd.DataFrame:
    """Run a weight backtest and subtract Almgren-Chriss execution costs."""
    if capital_base <= 0.0:
        raise ValueError("capital_base must be positive.")

    weight_series = _panel_series(weights, preferred="weight", name="weight")
    return_series = _panel_series(returns, name="forward_return")
    if weight_series.empty or return_series.empty:
        return pd.DataFrame(
            columns=["gross_return", "turnover", "execution_cost", "borrow_cost", "net_return", "cum_return"]
        )

    base_backtest = run_backtest(
        weight_series,
        return_series,
        cost_bps=0.0,
        borrow_cost_annual_bps=borrow_cost_annual_bps,
        freq=freq,
    )

    weights_wide = weight_series.unstack("ticker").sort_index().fillna(0.0)
    returns_wide = return_series.unstack("ticker").sort_index().fillna(0.0)
    dates = weights_wide.index.union(returns_wide.index).sort_values()
    tickers = weights_wide.columns.union(returns_wide.columns).sort_values()

    weights_wide = weights_wide.reindex(index=dates, columns=tickers).fillna(0.0)
    adv_wide = _wide_input(data=adv, dates=dates, tickers=tickers, preferred="adv", name="adv")
    sigma_wide = _wide_input(data=sigma_daily, dates=dates, tickers=tickers, preferred="sigma_daily", name="sigma_daily")
    weight_changes = weights_wide.diff().fillna(weights_wide)

    execution_costs: list[float] = []
    for date in dates:
        total_cost = 0.0
        for ticker in tickers:
            delta_weight = float(weight_changes.at[date, ticker])
            if abs(delta_weight) < 1e-12:
                continue

            order_shares = delta_weight * capital_base
            adv_value = float(adv_wide.at[date, ticker])
            sigma_value = float(sigma_wide.at[date, ticker])
            trajectory = almgren_chriss_trajectory(
                target_shares=order_shares,
                adv=adv_value,
                sigma_daily=sigma_value,
                volatility_scale=volatility_scale,
                temp_impact_coef=temp_impact_coef,
                perm_impact_coef=perm_impact_coef,
                risk_aversion=risk_aversion,
                horizon_days=horizon_days,
                n_slices=n_slices,
            )
            _, _, cost = cost_decomposition(
                trajectory=trajectory,
                adv=adv_value,
                sigma_daily=sigma_value,
                volatility_scale=volatility_scale,
                temp_impact_coef=temp_impact_coef,
                perm_impact_coef=perm_impact_coef,
                risk_aversion=risk_aversion,
                horizon_days=horizon_days,
            )
            total_cost += cost
        execution_costs.append(total_cost / capital_base)

    execution_cost_series = pd.Series(execution_costs, index=dates, name="execution_cost")
    gross_returns = base_backtest.gross_returns.reindex(dates).fillna(0.0)
    borrow_costs = base_backtest.borrow_costs.reindex(dates).fillna(0.0)
    turnover = base_backtest.turnover_series.reindex(dates).fillna(0.0)
    net_returns = gross_returns - execution_cost_series - borrow_costs
    cum_returns = (1.0 + net_returns).cumprod().rename("cum_return")

    return pd.concat(
        [
            gross_returns,
            turnover,
            execution_cost_series,
            borrow_costs,
            net_returns.rename("net_return"),
            cum_returns,
        ],
        axis=1,
    )
