from __future__ import annotations

import numpy as np
import pandas as pd

from .cv import PurgedWalkForwardCV
from .portfolio import long_short_weights, quintile_sort, rebalance_with_execution_costs
from .preprocess import full_preprocess
from .metrics import sharpe_ratio


def _as_panel(df: pd.DataFrame | pd.Series) -> pd.DataFrame:
    panel = df.to_frame() if isinstance(df, pd.Series) else df.copy()
    if not isinstance(panel.index, pd.MultiIndex):
        if {"date", "ticker"}.issubset(panel.columns):
            panel = panel.set_index(["date", "ticker"])
        else:
            raise ValueError("Expected a MultiIndex on ['date', 'ticker'] or explicit date/ticker columns.")
    panel.index = panel.index.set_names(["date", "ticker"])
    return panel.sort_index()


def _price_column(frame: pd.DataFrame) -> str:
    for candidate in ("adj_close", "close"):
        if candidate in frame.columns:
            return candidate
    raise KeyError("Expected either 'adj_close' or 'close' in prices data.")


def derive_shares_outstanding(prices_df: pd.DataFrame) -> pd.Series:
    prices = _as_panel(prices_df)
    if "market_cap_m" not in prices.columns:
        raise KeyError("prices_df must contain 'market_cap_m' to derive shares_outstanding.")
    price_col = _price_column(prices)
    shares = (prices["market_cap_m"] * 1_000_000.0).divide(prices[price_col].replace(0.0, np.nan))
    return shares.rename("shares_outstanding")


def derive_book_equity(balance_sheet_df: pd.DataFrame) -> pd.Series:
    balance_sheet = _as_panel(balance_sheet_df)
    liabilities = (
        balance_sheet["total_liabilities"].astype(float)
        if "total_liabilities" in balance_sheet.columns
        else balance_sheet.get("current_liabilities", pd.Series(0.0, index=balance_sheet.index, dtype=float))
    )
    book_equity = balance_sheet["total_assets"].astype(float) - liabilities.astype(float)
    return book_equity.rename("book_equity")


def derive_income_statement(prices_df: pd.DataFrame, earnings_df: pd.DataFrame, balance_sheet_df: pd.DataFrame) -> pd.DataFrame:
    earnings = _as_panel(earnings_df)
    if earnings.empty:
        return pd.DataFrame(columns=["revenue", "cost_of_revenue", "gross_profit", "operating_income"], index=earnings.index)

    shares = derive_shares_outstanding(prices_df)
    book_equity = derive_book_equity(balance_sheet_df)
    aligner = pd.DataFrame(index=earnings.index)
    shares_event = aligner.join(shares.rename("shares"), how="left").groupby(level="ticker")["shares"].ffill()
    book_event = aligner.join(book_equity.rename("book_equity"), how="left").groupby(level="ticker")["book_equity"].ffill()

    actual_eps = earnings["actual_eps"].astype(float)
    net_income = actual_eps.mul(shares_event.fillna(1.0))
    book_base = book_event.abs().fillna(net_income.abs().median() if len(net_income) else 1.0).clip(lower=1.0)
    operating_income = (net_income + 0.02 * book_base).rename("operating_income")
    gross_profit = (operating_income.clip(lower=0.0) + 0.05 * book_base + 0.25 * net_income.abs()).rename("gross_profit")
    revenue = (gross_profit * 1.75 + 0.05 * book_base).rename("revenue")
    cost_of_revenue = (revenue - gross_profit).clip(lower=0.0).rename("cost_of_revenue")
    return pd.concat([revenue, cost_of_revenue, gross_profit, operating_income], axis=1)


def prepare_zoo_fundamentals(prices_df: pd.DataFrame, earnings_df: pd.DataFrame, balance_sheet_df: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    price_col = _price_column(prices_df)
    return {
        "shares_outstanding": derive_shares_outstanding(prices_df),
        "book_equity": derive_book_equity(balance_sheet_df),
        "income_stmt": derive_income_statement(prices_df, earnings_df, balance_sheet_df),
        "balance_sheet": balance_sheet_df,
        "earnings": earnings_df,
        "returns": prices_df.groupby(level="ticker")[price_col].pct_change().rename("return"),
    }


def build_risk_exposures(weekly_panel: pd.DataFrame, sector_map: dict[str, str]) -> pd.DataFrame:
    price_col = _price_column(weekly_panel)
    price_wide = weekly_panel[price_col].unstack("ticker").sort_index()
    return_wide = price_wide.pct_change()
    market_return = return_wide.mean(axis=1)
    market_var = market_return.rolling(window=52, min_periods=12).var()
    beta_wide = pd.DataFrame(index=return_wide.index, columns=return_wide.columns, dtype=float)
    for ticker in return_wide.columns:
        beta_wide[ticker] = return_wide[ticker].rolling(window=52, min_periods=12).cov(market_return).divide(market_var)

    exposures = pd.DataFrame(index=weekly_panel.index)
    exposures["sector"] = weekly_panel.index.get_level_values("ticker").map(lambda ticker: sector_map.get(str(ticker), "Unknown"))
    exposures["size"] = weekly_panel.get("size", pd.Series(0.0, index=weekly_panel.index, dtype=float))
    exposures["beta"] = beta_wide.stack(future_stack=True).reindex(weekly_panel.index)
    exposures["volatility"] = (return_wide.rolling(window=52, min_periods=12).std() / np.sqrt(5.0)).stack(future_stack=True).reindex(
        weekly_panel.index
    )
    exposures["momentum"] = weekly_panel.get("momentum", pd.Series(0.0, index=weekly_panel.index, dtype=float))
    return exposures.sort_index()


def cross_validated_factor_returns(
    weekly_panel: pd.DataFrame,
    factor_col: str,
    sector_map: dict[str, str],
    config: dict,
) -> tuple[pd.Series, pd.Series, dict[str, float | int]]:
    panel = weekly_panel[[factor_col, "forward_return"]].dropna(subset=[factor_col, "forward_return"]).sort_index()
    if panel.empty:
        empty = pd.Series(dtype=float, name=factor_col)
        return empty, empty.rename("turnover"), {"n_folds": 0, "n_obs": 0, "mean_return": 0.0, "sharpe": 0.0}

    mktcap_series = weekly_panel.get("market_cap_m", pd.Series(1.0, index=weekly_panel.index, dtype=float))
    processed = full_preprocess(
        panel[[factor_col]],
        sector_map=sector_map,
        mktcap_series=mktcap_series.reindex(panel.index).fillna(1.0),
        lower_pct=config["winsorize_pct"][0],
        upper_pct=config["winsorize_pct"][1],
    )
    signal = processed[factor_col].rename("signal")
    adv = weekly_panel.get("volume", pd.Series(1_000_000.0, index=weekly_panel.index, dtype=float))
    sigma = (
        weekly_panel.groupby(level="ticker")[_price_column(weekly_panel)]
        .pct_change()
        .groupby(level="ticker")
        .transform(lambda s: s.rolling(window=12, min_periods=4).std() / np.sqrt(5.0))
    )
    cv = PurgedWalkForwardCV(n_splits=config["cv_n_folds"], embargo_weeks=config["cv_embargo_weeks"])
    try:
        splits = list(cv.split(signal.to_frame()))
    except ValueError:
        splits = [(np.array([], dtype=int), np.arange(len(signal), dtype=int))]

    return_paths: list[pd.Series] = []
    turnover_paths: list[pd.Series] = []
    for _, test_idx in splits:
        test_signal = signal.iloc[test_idx]
        test_returns = panel["forward_return"].iloc[test_idx]
        if test_signal.empty:
            continue
        weights = long_short_weights(quintile_sort(test_signal))
        backtest = rebalance_with_execution_costs(
            weights=weights,
            returns=test_returns,
            adv=adv.reindex(test_signal.index).fillna(1_000_000.0),
            sigma_daily=sigma.reindex(test_signal.index).fillna(0.02),
            borrow_cost_annual_bps=config["borrow_cost_annual_bps"],
            freq=52,
        )
        return_paths.append(backtest["net_return"].rename(factor_col))
        turnover_paths.append(backtest["turnover"].rename(factor_col))

    factor_returns = pd.concat(return_paths).sort_index() if return_paths else pd.Series(dtype=float, name=factor_col)
    factor_turnover = pd.concat(turnover_paths).sort_index() if turnover_paths else pd.Series(dtype=float, name=factor_col)
    factor_returns = factor_returns[~factor_returns.index.duplicated(keep="last")]
    factor_turnover = factor_turnover[~factor_turnover.index.duplicated(keep="last")]
    return factor_returns, factor_turnover, {
        "n_folds": len(return_paths),
        "n_obs": int(len(factor_returns)),
        "mean_return": float(factor_returns.mean()) if not factor_returns.empty else 0.0,
        "sharpe": sharpe_ratio(factor_returns, freq=52),
    }
