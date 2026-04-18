from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    gross_returns: pd.Series
    returns_series: pd.Series
    cum_returns: pd.Series
    drawdown: pd.Series
    turnover_series: pd.Series
    transaction_costs: pd.Series
    borrow_costs: pd.Series
    gross_sharpe: float
    net_sharpe: float


def _panel_series(data: pd.DataFrame | pd.Series, preferred: str | None = None) -> pd.Series:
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
    return series.sort_index()


def run_backtest(
    weights: pd.DataFrame | pd.Series,
    returns: pd.DataFrame | pd.Series,
    cost_bps: float,
    borrow_cost_annual_bps: float = 0.0,
    freq: int = 52,
) -> BacktestResult:
    weight_series = _panel_series(weights, preferred="weight")
    return_series = _panel_series(returns)

    weights_wide = weight_series.unstack("ticker").sort_index().fillna(0.0)
    returns_wide = return_series.unstack("ticker").sort_index().fillna(0.0)

    dates = weights_wide.index.union(returns_wide.index).sort_values()
    weights_wide = weights_wide.reindex(dates).fillna(0.0)
    returns_wide = returns_wide.reindex(dates).fillna(0.0)

    lagged_weights = weights_wide.shift(1).fillna(0.0)
    gross_returns = (lagged_weights * returns_wide).sum(axis=1)
    turnover = 0.5 * weights_wide.diff().abs().sum(axis=1).fillna(0.0)
    transaction_costs = turnover * (cost_bps / 10_000.0)
    short_exposure = lagged_weights.clip(upper=0.0).abs().sum(axis=1)
    borrow_costs = short_exposure * (borrow_cost_annual_bps / 10_000.0 / freq)
    net_returns = gross_returns - transaction_costs - borrow_costs

    cum_returns = (1.0 + net_returns).cumprod()
    drawdown = (cum_returns / cum_returns.cummax()) - 1.0

    gross_std = gross_returns.std()
    std = net_returns.std()
    gross_sharpe = 0.0 if gross_std == 0 or pd.isna(gross_std) else float(np.sqrt(freq) * gross_returns.mean() / gross_std)
    net_sharpe = 0.0 if std == 0 or pd.isna(std) else float(np.sqrt(freq) * net_returns.mean() / std)

    return BacktestResult(
        gross_returns=gross_returns.rename("gross_return"),
        returns_series=net_returns.rename("net_return"),
        cum_returns=cum_returns.rename("cum_return"),
        drawdown=drawdown.rename("drawdown"),
        turnover_series=turnover.rename("turnover"),
        transaction_costs=transaction_costs.rename("transaction_cost"),
        borrow_costs=borrow_costs.rename("borrow_cost"),
        gross_sharpe=gross_sharpe,
        net_sharpe=net_sharpe,
    )
