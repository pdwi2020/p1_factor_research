from __future__ import annotations

import pandas as pd

from p1.factors import align_factors, compute_accruals, compute_sue


def _earnings_frame(actuals, expecteds):
    dates = pd.date_range("2021-01-01", periods=len(actuals), freq="QE")
    index = pd.MultiIndex.from_arrays([dates, ["AAA"] * len(dates)], names=["date", "ticker"])
    return pd.DataFrame({"actual_eps": actuals, "expected_eps": expecteds}, index=index)


def test_sue_positive_surprise():
    earnings = _earnings_frame([1.0, 1.2, 1.3, 1.7], [0.9, 1.0, 1.1, 1.2])
    sue = compute_sue(earnings)
    assert sue.iloc[-1] > 0


def test_sue_negative_surprise():
    earnings = _earnings_frame([1.0, 1.2, 1.3, 0.8], [0.9, 1.0, 1.1, 1.2])
    sue = compute_sue(earnings)
    assert sue.iloc[-1] < 0


def test_accruals_sign():
    dates = pd.to_datetime(["2021-03-31", "2021-06-30"])
    index = pd.MultiIndex.from_arrays([dates, ["AAA", "AAA"]], names=["date", "ticker"])
    balance_sheet = pd.DataFrame(
        {
            "current_assets": [100.0, 130.0],
            "cash": [10.0, 10.0],
            "current_liabilities": [60.0, 70.0],
            "short_term_debt": [5.0, 5.0],
            "taxes_payable": [2.0, 2.0],
            "depreciation": [2.0, 1.0],
            "total_assets": [200.0, 210.0],
        },
        index=index,
    )
    accruals = compute_accruals(balance_sheet)
    assert accruals.iloc[-1] > 0


def test_accruals_handles_missing_cash():
    dates = pd.to_datetime(["2021-03-31", "2021-06-30"])
    index = pd.MultiIndex.from_arrays([dates, ["AAA", "AAA"]], names=["date", "ticker"])
    balance_sheet = pd.DataFrame(
        {
            "current_assets": [100.0, 130.0],
            "cash": [10.0, None],
            "current_liabilities": [60.0, 70.0],
            "short_term_debt": [5.0, 5.0],
            "taxes_payable": [2.0, 2.0],
            "depreciation": [2.0, 1.0],
            "total_assets": [200.0, 210.0],
        },
        index=index,
    )
    accruals = compute_accruals(balance_sheet)
    assert pd.notna(accruals.iloc[-1])


def test_factors_no_lookahead():
    truncated = _earnings_frame([1.0, 1.2, 1.3, 1.4], [0.9, 1.0, 1.1, 1.2])
    extended = _earnings_frame([1.0, 1.2, 1.3, 1.4, 3.5], [0.9, 1.0, 1.1, 1.2, 1.3])
    truncated_sue = compute_sue(truncated)
    extended_sue = compute_sue(extended)
    assert truncated_sue.iloc[-1] == extended_sue.iloc[-2]


def test_align_factors_forward_fills_after_effective_date():
    dates = pd.to_datetime(["2021-01-06", "2021-01-07", "2021-01-08"])
    prices_index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "ticker"])
    prices = pd.DataFrame({"adj_close": [10.0, 10.5, 11.0]}, index=prices_index)

    event_index = pd.MultiIndex.from_tuples([(pd.Timestamp("2021-01-07"), "AAA")], names=["date", "ticker"])
    sue = pd.Series([1.75], index=event_index, name="sue")
    accruals = pd.Series([0.2], index=event_index, name="accruals")

    aligned = align_factors(prices, sue, accruals)

    assert pd.isna(aligned.loc[(pd.Timestamp("2021-01-06"), "AAA"), "sue"])
    assert aligned.loc[(pd.Timestamp("2021-01-07"), "AAA"), "sue"] == 1.75
    assert aligned.loc[(pd.Timestamp("2021-01-08"), "AAA"), "sue"] == 1.75
