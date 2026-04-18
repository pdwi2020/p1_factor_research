from __future__ import annotations

import numpy as np
import pandas as pd

from p1.factors import (
    FACTOR_COLUMNS,
    build_factor_zoo,
    compute_low_vol,
    compute_momentum,
    compute_size,
)


def _synthetic_inputs() -> tuple[pd.DataFrame, dict[str, pd.DataFrame | pd.Series]]:
    dates = pd.bdate_range("2021-01-01", periods=320)
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    shares_map = {"AAA": 8_000_000.0, "BBB": 16_000_000.0, "CCC": 32_000_000.0, "DDD": 64_000_000.0}
    slope_map = {"AAA": 0.12, "BBB": 0.08, "CCC": 0.05, "DDD": 0.02}

    price_rows: list[dict[str, object]] = []
    for ticker in tickers:
        base = {"AAA": 20.0, "BBB": 25.0, "CCC": 30.0, "DDD": 35.0}[ticker]
        trend = np.linspace(0.0, slope_map[ticker] * len(dates), len(dates))
        path = base + trend
        if ticker == "AAA":
            path[-21:] = path[-21:] - np.linspace(4.0, 7.0, 21)
        for date, price in zip(dates, path, strict=True):
            price_rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "adj_close": price,
                    "close": price,
                    "market_cap_m": (price * shares_map[ticker]) / 1_000_000.0,
                    "volume": 1_500_000 + 25_000 * tickers.index(ticker),
                }
            )

    prices = pd.DataFrame(price_rows).set_index(["date", "ticker"]).sort_index()
    shares = pd.Series(
        [shares_map[ticker] for ticker in tickers],
        index=pd.MultiIndex.from_product([[dates[0]], tickers], names=["date", "ticker"]),
        name="shares_outstanding",
    )

    event_dates = pd.to_datetime(["2021-03-31", "2021-06-30", "2021-09-30", "2021-12-31"])
    balance_rows: list[dict[str, object]] = []
    income_rows: list[dict[str, object]] = []
    earnings_rows: list[dict[str, object]] = []
    for period_idx, event_date in enumerate(event_dates):
        for ticker_idx, ticker in enumerate(tickers):
            base_assets = 200.0 + 20.0 * ticker_idx + 10.0 * period_idx
            current_liabilities = 70.0 + 5.0 * ticker_idx + 4.0 * period_idx
            book_equity = 120.0 + 18.0 * ticker_idx + 6.0 * period_idx
            gross_profit = 30.0 + 4.0 * ticker_idx + 2.5 * period_idx
            operating_income = 15.0 + 3.0 * ticker_idx + 1.5 * period_idx
            revenue = gross_profit * 1.8
            earnings_rows.append(
                {
                    "date": event_date,
                    "ticker": ticker,
                    "actual_eps": 1.0 + 0.08 * ticker_idx + 0.03 * period_idx,
                    "expected_eps": 0.95 + 0.06 * ticker_idx + 0.02 * period_idx,
                }
            )
            balance_rows.append(
                {
                    "date": event_date,
                    "ticker": ticker,
                    "current_assets": 100.0 + 8.0 * ticker_idx + 5.0 * period_idx,
                    "cash": 12.0 + ticker_idx,
                    "current_liabilities": current_liabilities,
                    "short_term_debt": 8.0 + 0.5 * ticker_idx,
                    "taxes_payable": 3.0 + 0.2 * ticker_idx,
                    "depreciation": 2.0 + 0.1 * period_idx,
                    "total_assets": base_assets,
                    "book_equity": book_equity,
                }
            )
            income_rows.append(
                {
                    "date": event_date,
                    "ticker": ticker,
                    "revenue": revenue,
                    "cost_of_revenue": revenue - gross_profit,
                    "gross_profit": gross_profit,
                    "operating_income": operating_income,
                }
            )

    fundamentals = {
        "shares_outstanding": shares,
        "book_equity": pd.DataFrame(balance_rows).set_index(["date", "ticker"]).sort_index()[["book_equity"]],
        "income_stmt": pd.DataFrame(income_rows).set_index(["date", "ticker"]).sort_index(),
        "balance_sheet": pd.DataFrame(balance_rows).set_index(["date", "ticker"]).sort_index(),
        "earnings": pd.DataFrame(earnings_rows).set_index(["date", "ticker"]).sort_index(),
    }
    return prices, fundamentals


def test_compute_size_prefers_smaller_market_caps() -> None:
    prices, fundamentals = _synthetic_inputs()
    sample_date = prices.index.get_level_values("date").min()
    price_slice = prices.loc[(sample_date, slice(None)), :]
    size = compute_size(price_slice, fundamentals["shares_outstanding"])

    assert size.loc[(sample_date, "AAA")] > size.loc[(sample_date, "DDD")]


def test_compute_momentum_ignores_last_month_reversal() -> None:
    prices, _ = _synthetic_inputs()
    momentum = compute_momentum(prices, lookback=252, skip=21)
    last_date = prices.index.get_level_values("date").max()

    assert momentum.loc[(last_date, "AAA")] > momentum.loc[(last_date, "DDD")]


def test_compute_low_vol_rewards_stable_series() -> None:
    dates = pd.bdate_range("2021-01-01", periods=280)
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "ticker"])
    stable = np.full(len(dates), 0.001)
    noisy = np.where(np.arange(len(dates)) % 2 == 0, 0.03, -0.03)
    values = np.column_stack([stable, noisy]).reshape(-1)
    returns = pd.Series(values, index=index, name="return")

    low_vol = compute_low_vol(returns, window=126)
    last_date = dates[-1]

    assert low_vol.loc[(last_date, "AAA")] > low_vol.loc[(last_date, "BBB")]


def test_build_factor_zoo_returns_expected_columns_and_forward_fills() -> None:
    prices, fundamentals = _synthetic_inputs()
    zoo = build_factor_zoo(prices, fundamentals)
    event_dates = fundamentals["earnings"].index.get_level_values("date").unique().sort_values()
    first_event = event_dates[0]
    third_event = event_dates[2]
    next_date = prices.index.get_level_values("date")[prices.index.get_level_values("date") > third_event][0]

    assert zoo.columns.tolist() == FACTOR_COLUMNS
    assert zoo.index.equals(prices.index)
    assert pd.isna(zoo.loc[(first_event - pd.offsets.BDay(1), "AAA"), "sue"])
    assert pd.notna(zoo.loc[(third_event, "AAA"), "sue"])
    assert pd.notna(zoo.loc[(next_date, "AAA"), "sue"])


def test_build_factor_zoo_handles_empty_prices() -> None:
    empty_index = pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"])
    prices = pd.DataFrame(columns=["adj_close", "market_cap_m"], index=empty_index)
    zoo = build_factor_zoo(prices, {"balance_sheet": prices, "income_stmt": prices})

    assert zoo.empty
    assert zoo.columns.tolist() == FACTOR_COLUMNS


def test_factor_zoo_is_stable_to_future_fundamental_updates() -> None:
    prices, fundamentals = _synthetic_inputs()
    truncated_balance = fundamentals["balance_sheet"].iloc[:-4]
    truncated_income = fundamentals["income_stmt"].iloc[:-4]
    truncated_earnings = fundamentals["earnings"].iloc[:-4]

    zoo_truncated = build_factor_zoo(
        prices,
        {
            **fundamentals,
            "balance_sheet": truncated_balance,
            "book_equity": truncated_balance[["book_equity"]],
            "income_stmt": truncated_income,
            "earnings": truncated_earnings,
        },
    )
    zoo_full = build_factor_zoo(prices, fundamentals)
    compare_date = truncated_earnings.index.get_level_values("date").max()

    pd.testing.assert_series_equal(
        zoo_truncated.xs(compare_date, level="date").sort_index()["quality"],
        zoo_full.xs(compare_date, level="date").sort_index()["quality"],
    )
