from __future__ import annotations

import numpy as np
import pandas as pd


FACTOR_COLUMNS = [
    "size",
    "value",
    "profitability",
    "investment",
    "momentum",
    "quality",
    "low_vol",
    "sue",
    "accruals",
]


def _as_panel(df: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(df, pd.Series):
        df = df.to_frame()
    panel = df.copy()
    if not isinstance(panel.index, pd.MultiIndex):
        if {"date", "ticker"}.issubset(panel.columns):
            panel = panel.set_index(["date", "ticker"])
        else:
            raise ValueError("Expected a MultiIndex on ['date', 'ticker'] or explicit date/ticker columns.")
    date_index = pd.DatetimeIndex(pd.to_datetime(panel.index.get_level_values("date")))
    ticker_index = panel.index.get_level_values("ticker").astype(str)
    if date_index.tz is not None:
        date_index = date_index.tz_localize(None)
    panel.index = pd.MultiIndex.from_arrays([date_index, ticker_index], names=["date", "ticker"])
    return panel.sort_index()


def _prefer_series(
    data: pd.DataFrame | pd.Series,
    candidates: tuple[str, ...],
    name: str,
    *,
    default: float | None = None,
) -> pd.Series:
    panel = _as_panel(data)
    for column in candidates:
        if column in panel.columns:
            return panel[column].astype(float).rename(name)
    if default is not None:
        return pd.Series(default, index=panel.index, dtype=float, name=name)
    raise KeyError(f"Expected one of {list(candidates)} in the input data.")


def _price_series(prices_df: pd.DataFrame) -> pd.Series:
    return _prefer_series(prices_df, ("adj_close", "close"), "price")


def _cross_sectional_rank(series: pd.Series, name: str) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float, name=name)

    ranked = series.groupby(level="date", group_keys=False).apply(_rank_group)
    ranked.name = name
    return ranked.sort_index()


def _rank_group(group: pd.Series) -> pd.Series:
    valid = group.dropna()
    output = pd.Series(np.nan, index=group.index, dtype=float)
    if valid.empty:
        return output
    if valid.nunique(dropna=True) <= 1:
        output.loc[valid.index] = 0.0
        return output
    pct_rank = valid.rank(method="average", pct=True)
    output.loc[valid.index] = 2.0 * pct_rank - 1.0
    return output


def _forward_fill_to_index(target_index: pd.MultiIndex, series: pd.Series, name: str) -> pd.Series:
    if len(target_index) == 0:
        return pd.Series(dtype=float, name=name)
    target_frame = pd.DataFrame(index=target_index)
    aligned = target_frame.join(series.rename(name), how="left")
    return aligned.groupby(level="ticker")[name].ffill().rename(name)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator.astype(float).divide(denominator.astype(float).replace(0.0, np.nan))
    return result.replace([np.inf, -np.inf], np.nan)


def _market_cap_series(prices_df: pd.DataFrame, shares_outstanding_df: pd.DataFrame | pd.Series | None = None) -> pd.Series:
    prices = _as_panel(prices_df)
    if "market_cap_m" in prices.columns:
        market_cap = prices["market_cap_m"].astype(float) * 1_000_000.0
        market_cap.name = "market_cap"
        return market_cap

    if shares_outstanding_df is None:
        raise KeyError("Either prices_df must contain 'market_cap_m' or shares_outstanding_df must be provided.")

    price = _price_series(prices)
    shares = _forward_fill_to_index(
        prices.index,
        _prefer_series(
            shares_outstanding_df,
            ("shares_outstanding", "shares", "common_shares_outstanding"),
            "shares_outstanding",
        ),
        "shares_outstanding",
    )
    market_cap = (price * shares).where((price > 0.0) & (shares > 0.0)).rename("market_cap")
    return market_cap


def _book_equity_series(book_equity_df: pd.DataFrame | pd.Series, target_index: pd.MultiIndex) -> pd.Series:
    panel = _as_panel(book_equity_df)
    if "book_equity" in panel.columns:
        book = panel["book_equity"].astype(float)
    elif "total_assets" in panel.columns:
        liabilities = panel["total_liabilities"].astype(float) if "total_liabilities" in panel.columns else panel.get(
            "current_liabilities",
            pd.Series(0.0, index=panel.index, dtype=float),
        )
        book = (panel["total_assets"].astype(float) - liabilities.astype(float)).rename("book_equity")
    else:
        raise KeyError("book_equity_df must contain 'book_equity' or 'total_assets'.")
    return _forward_fill_to_index(target_index, book.rename("book_equity"), "book_equity")


def compute_sue(earnings_df: pd.DataFrame) -> pd.Series:
    df = _as_panel(earnings_df)
    if df.empty:
        return pd.Series(dtype=float, name="sue")

    if "actual_eps" not in df.columns:
        raise KeyError("earnings_df must contain 'actual_eps'.")

    expected = df["expected_eps"] if "expected_eps" in df.columns else df.groupby(level="ticker")["actual_eps"].shift(1)
    surprise = df["actual_eps"] - expected
    trailing_std = surprise.groupby(level="ticker").transform(lambda s: s.rolling(window=8, min_periods=2).std().shift(1))
    fallback_std = surprise.groupby(level="ticker").transform(lambda s: s.expanding(min_periods=2).std().shift(1))
    denom = trailing_std.fillna(fallback_std).replace(0, np.nan)
    sue = (surprise / denom).rename("sue")
    return sue.sort_index()


def compute_accruals(balance_sheet_df: pd.DataFrame) -> pd.Series:
    df = _as_panel(balance_sheet_df)
    if df.empty:
        return pd.Series(dtype=float, name="accruals")

    required = {"current_assets", "current_liabilities", "total_assets"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"balance_sheet_df missing required columns: {sorted(missing)}")

    cash = df["cash"].fillna(0.0) if "cash" in df.columns else 0.0
    short_term_debt = df["short_term_debt"].fillna(0.0) if "short_term_debt" in df.columns else 0.0
    taxes_payable = df["taxes_payable"].fillna(0.0) if "taxes_payable" in df.columns else 0.0
    depreciation = df["depreciation"].fillna(0.0) if "depreciation" in df.columns else 0.0

    working_capital = (df["current_assets"] - cash) - (df["current_liabilities"] - short_term_debt - taxes_payable)
    delta_working_capital = working_capital.groupby(level="ticker").diff()
    avg_assets = (df["total_assets"] + df.groupby(level="ticker")["total_assets"].shift(1)) / 2.0
    accruals = ((delta_working_capital - depreciation) / avg_assets).rename("accruals")
    return accruals.sort_index()


def compute_size(prices_df: pd.DataFrame, shares_outstanding_df: pd.DataFrame | pd.Series) -> pd.Series:
    prices = _as_panel(prices_df)
    if prices.empty:
        return pd.Series(dtype=float, name="size")

    market_cap = _market_cap_series(prices, shares_outstanding_df)
    raw_signal = -np.log(market_cap.where(market_cap > 0.0))
    return _cross_sectional_rank(raw_signal.rename("size"), "size")


def compute_value(prices_df: pd.DataFrame, book_equity_df: pd.DataFrame | pd.Series) -> pd.Series:
    prices = _as_panel(prices_df)
    if prices.empty:
        return pd.Series(dtype=float, name="value")

    book_equity = _book_equity_series(book_equity_df, prices.index)
    market_cap = _market_cap_series(prices)
    value = _safe_divide(book_equity, market_cap)
    return _cross_sectional_rank(value.rename("value"), "value")


def compute_profitability(income_stmt_df: pd.DataFrame, book_equity_df: pd.DataFrame | pd.Series) -> pd.Series:
    income = _as_panel(income_stmt_df)
    if income.empty:
        return pd.Series(dtype=float, name="profitability")

    if "operating_income" in income.columns:
        operating_income = income["operating_income"].astype(float)
    elif {"revenue", "cost_of_revenue"}.issubset(income.columns):
        operating_income = (income["revenue"].astype(float) - income["cost_of_revenue"].astype(float)).rename(
            "operating_income"
        )
    else:
        raise KeyError("income_stmt_df must contain 'operating_income' or both 'revenue' and 'cost_of_revenue'.")

    book_equity = _book_equity_series(book_equity_df, income.index)
    lagged_book = book_equity.groupby(level="ticker").shift(1).fillna(book_equity)
    profitability = _safe_divide(operating_income, lagged_book)
    return _cross_sectional_rank(profitability.rename("profitability"), "profitability")


def compute_investment(balance_sheet_df: pd.DataFrame) -> pd.Series:
    balance_sheet = _as_panel(balance_sheet_df)
    if balance_sheet.empty:
        return pd.Series(dtype=float, name="investment")
    if "total_assets" not in balance_sheet.columns:
        raise KeyError("balance_sheet_df must contain 'total_assets'.")

    total_assets = balance_sheet["total_assets"].astype(float)
    asset_growth = total_assets.groupby(level="ticker").pct_change()
    investment = (-asset_growth).rename("investment")
    return _cross_sectional_rank(investment, "investment")


def compute_momentum(prices_df: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.Series:
    prices = _as_panel(prices_df)
    if prices.empty:
        return pd.Series(dtype=float, name="momentum")

    price = _price_series(prices)
    lagged = price.groupby(level="ticker").shift(skip)
    base = price.groupby(level="ticker").shift(lookback + skip)
    momentum = _safe_divide(lagged, base) - 1.0
    return _cross_sectional_rank(momentum.rename("momentum"), "momentum")


def compute_quality(income_stmt_df: pd.DataFrame, balance_sheet_df: pd.DataFrame) -> pd.Series:
    income = _as_panel(income_stmt_df)
    balance_sheet = _as_panel(balance_sheet_df)
    if income.empty or balance_sheet.empty:
        return pd.Series(dtype=float, name="quality")
    if "total_assets" not in balance_sheet.columns:
        raise KeyError("balance_sheet_df must contain 'total_assets'.")

    if "gross_profit" in income.columns:
        gross_profit = income["gross_profit"].astype(float)
    elif {"revenue", "cost_of_revenue"}.issubset(income.columns):
        gross_profit = (income["revenue"].astype(float) - income["cost_of_revenue"].astype(float)).rename("gross_profit")
    else:
        raise KeyError("income_stmt_df must contain 'gross_profit' or both 'revenue' and 'cost_of_revenue'.")

    total_assets = _forward_fill_to_index(
        income.index,
        balance_sheet["total_assets"].astype(float).rename("total_assets"),
        "total_assets",
    )
    lagged_assets = total_assets.groupby(level="ticker").shift(1).fillna(total_assets)
    quality = _safe_divide(gross_profit, lagged_assets)
    return _cross_sectional_rank(quality.rename("quality"), "quality")


def compute_low_vol(returns_df: pd.DataFrame | pd.Series, window: int = 252) -> pd.Series:
    returns = _prefer_series(returns_df, ("return", "returns", "forward_return"), "return")
    if returns.empty:
        return pd.Series(dtype=float, name="low_vol")
    trailing_vol = returns.groupby(level="ticker").transform(
        lambda s: s.rolling(window=window, min_periods=max(20, window // 5)).std().shift(1)
    )
    low_vol = (-trailing_vol).rename("low_vol")
    return _cross_sectional_rank(low_vol, "low_vol")


def build_factor_zoo(prices_df: pd.DataFrame, fundamentals_dict: dict[str, pd.DataFrame | pd.Series]) -> pd.DataFrame:
    prices = _as_panel(prices_df)
    if prices.empty:
        return pd.DataFrame(columns=FACTOR_COLUMNS, index=prices.index)

    shares_outstanding = fundamentals_dict.get("shares_outstanding")
    if shares_outstanding is None:
        if "market_cap_m" not in prices.columns:
            raise KeyError("fundamentals_dict must contain 'shares_outstanding' when prices_df lacks 'market_cap_m'.")
        shares_outstanding = (prices["market_cap_m"] * 1_000_000.0 / _price_series(prices)).rename("shares_outstanding")

    balance_sheet = fundamentals_dict.get("balance_sheet")
    if balance_sheet is None:
        raise KeyError("fundamentals_dict must contain 'balance_sheet'.")

    book_equity = fundamentals_dict.get("book_equity")
    if book_equity is None:
        book_equity = _derive_book_equity(balance_sheet)

    income_stmt = fundamentals_dict.get("income_stmt")
    if income_stmt is None:
        raise KeyError("fundamentals_dict must contain 'income_stmt'.")

    returns_df = fundamentals_dict.get("returns")
    if returns_df is None:
        returns_df = _price_series(prices).groupby(level="ticker").pct_change().rename("return")
    earnings = fundamentals_dict.get("earnings")
    sue_series = compute_sue(earnings) if earnings is not None else pd.Series(dtype=float, name="sue")

    factor_frame = pd.concat(
        [
            _forward_fill_to_index(prices.index, compute_size(prices, shares_outstanding), "size"),
            _forward_fill_to_index(prices.index, compute_value(prices, book_equity), "value"),
            _forward_fill_to_index(prices.index, compute_profitability(income_stmt, book_equity), "profitability"),
            _forward_fill_to_index(prices.index, compute_investment(balance_sheet), "investment"),
            compute_momentum(prices).reindex(prices.index),
            _forward_fill_to_index(prices.index, compute_quality(income_stmt, balance_sheet), "quality"),
            compute_low_vol(returns_df).reindex(prices.index),
            _forward_fill_to_index(prices.index, sue_series, "sue"),
            _forward_fill_to_index(prices.index, compute_accruals(balance_sheet), "accruals"),
        ],
        axis=1,
    )

    factor_frame = factor_frame.loc[:, FACTOR_COLUMNS]
    for column in factor_frame.columns:
        factor_frame[column] = _cross_sectional_rank(factor_frame[column].rename(column), column)
    return factor_frame.sort_index()


def _derive_book_equity(balance_sheet_df: pd.DataFrame | pd.Series) -> pd.Series:
    balance_sheet = _as_panel(balance_sheet_df)
    liabilities = (
        balance_sheet["total_liabilities"].astype(float)
        if "total_liabilities" in balance_sheet.columns
        else balance_sheet.get("current_liabilities", pd.Series(0.0, index=balance_sheet.index, dtype=float))
    )
    book_equity = (balance_sheet["total_assets"].astype(float) - liabilities.astype(float)).rename("book_equity")
    return book_equity


def align_factors(prices_df: pd.DataFrame, sue_series: pd.Series, accruals_series: pd.Series) -> pd.DataFrame:
    prices = _as_panel(prices_df)
    signal_frame = pd.concat([sue_series.rename("sue"), accruals_series.rename("accruals")], axis=1)
    aligned = prices.join(signal_frame, how="left")

    if {"sue", "accruals"}.issubset(aligned.columns):
        aligned[["sue", "accruals"]] = aligned.groupby(level="ticker")[["sue", "accruals"]].ffill()

    price_col = None
    for candidate in ["adj_close", "close"]:
        if candidate in aligned.columns:
            price_col = candidate
            break

    if price_col is not None:
        aligned["forward_return"] = aligned.groupby(level="ticker")[price_col].pct_change().shift(-1)

    return aligned.sort_index()
