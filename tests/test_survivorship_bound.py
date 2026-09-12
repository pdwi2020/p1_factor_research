from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p1.survivorship_bound import (
    build_umd_weights,
    compare_return_series,
    compare_umd,
    daily_umd_returns,
    run_survivorship_bound,
)


def _monthly_sort_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2020-01-31", periods=13, freq="ME")
    tickers = ["SL", "SN", "SW", "BL", "BN", "BW"]
    slopes = pd.Series({"SL": -0.03, "SN": 0.0, "SW": 0.03, "BL": -0.03, "BN": 0.0, "BW": 0.03})
    prices = pd.DataFrame(
        {ticker: 20.0 * np.exp(slopes[ticker] * np.arange(len(dates))) for ticker in tickers},
        index=dates,
    )
    size_proxy = pd.DataFrame(
        {
            "SL": 1.0,
            "SN": 1.0,
            "SW": 1.0,
            "BL": 100.0,
            "BN": 100.0,
            "BW": 100.0,
        },
        index=dates,
    )
    eligibility = pd.DataFrame(True, index=dates, columns=tickers)
    return prices, size_proxy, eligibility


def test_build_umd_weights_forms_expected_four_legs() -> None:
    prices, size_proxy, eligibility = _monthly_sort_inputs()

    weights = build_umd_weights(prices, size_proxy, eligibility)
    final = weights.iloc[-1]

    assert final[["SW", "BW"]].tolist() == pytest.approx([0.5, 0.5])
    assert final[["SL", "BL"]].tolist() == pytest.approx([-0.5, -0.5])
    assert final[["SN", "BN"]].tolist() == pytest.approx([0.0, 0.0])
    assert final.sum() == pytest.approx(0.0)


def test_daily_umd_returns_applies_weights_in_following_month() -> None:
    dates = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
    prices = pd.DataFrame(
        {
            "WIN": [100.0, 100.0, 110.0, 121.0],
            "LOSE": [100.0, 100.0, 95.0, 90.25],
        },
        index=dates,
    )
    weights = pd.DataFrame(
        [[1.0, -1.0]],
        index=pd.DatetimeIndex(["2024-01-31"], name="formation_date"),
        columns=["WIN", "LOSE"],
    )

    factor = daily_umd_returns(prices, weights)

    assert factor.index.tolist() == [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-02")]
    assert factor.tolist() == pytest.approx([0.15, 0.15])


def test_compare_return_series_reports_annualized_gap_and_tracking_error() -> None:
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    french = pd.Series([0.00, 0.01, -0.01, 0.02], index=dates)
    replica = french + 0.001

    result = compare_return_series(replica, french, frequency="daily")

    assert result["correlation"] == pytest.approx(1.0)
    assert result["annualized_mean_gap"] == pytest.approx(0.252)
    assert result["tracking_error"] == pytest.approx(0.0, abs=1e-14)


def test_compare_umd_excludes_an_incomplete_final_month() -> None:
    french_dates = pd.date_range("2024-01-02", "2024-03-29", freq="B")
    replica_dates = french_dates[french_dates <= "2024-03-15"]
    replica = pd.Series(np.linspace(-0.001, 0.002, len(replica_dates)), index=replica_dates)
    french_daily = pd.Series(np.linspace(-0.002, 0.003, len(french_dates)), index=french_dates)
    french_monthly = pd.Series(
        [0.01, 0.02, -0.01],
        index=pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-31"]),
    )

    comparison = compare_umd(replica, french_daily, french_monthly)
    monthly = comparison.set_index("frequency").loc["monthly"]

    assert monthly["n_observations"] == 2
    assert monthly["overlap_end"] == "2024-02-29"


def test_run_survivorship_bound_writes_table_and_figure(tmp_path) -> None:
    panel_dir = tmp_path / "panel"
    french_dir = tmp_path / "french"
    output_dir = tmp_path / "published"
    panel_dir.mkdir()
    french_dir.mkdir()

    dates = pd.date_range("2020-01-02", "2021-06-30", freq="B")
    tickers = ["SL", "SN", "SW", "BL", "BN", "BW"]
    slopes = {"SL": -0.001, "SN": 0.0, "SW": 0.001, "BL": -0.001, "BN": 0.0, "BW": 0.001}
    prices = pd.DataFrame(
        {ticker: 20.0 * np.exp(slopes[ticker] * np.arange(len(dates))) for ticker in tickers},
        index=dates,
    )
    prices.index.name = "date"
    long_panel = prices.stack().rename("adj_close").rename_axis(index=["date", "ticker"]).reset_index()
    long_panel["raw_close"] = long_panel["adj_close"]
    long_panel["close"] = long_panel["adj_close"]
    long_panel["volume"] = long_panel["ticker"].map(
        {"SL": 1_000_000.0, "SN": 1_000_000.0, "SW": 1_000_000.0,
         "BL": 100_000_000.0, "BN": 100_000_000.0, "BW": 100_000_000.0}
    )
    long_panel.to_parquet(panel_dir / "panel_long.parquet", index=False)
    prices.to_parquet(panel_dir / "panel_adj_close.parquet")
    pd.DataFrame(
        {
            "ticker": tickers,
            "shares": [1.0, 1.0, 1.0, 100.0, 100.0, 100.0],
        }
    ).to_csv(panel_dir / "universe.csv", index=False)

    daily_source = pd.DataFrame({"date": dates, "mom": np.linspace(-0.002, 0.002, len(dates))})
    daily_source.to_csv(french_dir / "momentum_daily.csv", index=False)
    monthly_dates = pd.date_range(dates.min(), dates.max(), freq="ME")
    pd.DataFrame(
        {"date": monthly_dates, "mom": np.linspace(-0.01, 0.01, len(monthly_dates))}
    ).to_csv(french_dir / "momentum_monthly.csv", index=False)

    comparison = run_survivorship_bound(panel_dir, french_dir, output_dir)

    assert comparison["frequency"].tolist() == ["daily", "monthly"]
    assert (output_dir / "survivorship_bound.csv").exists()
    assert (output_dir / "survivorship_bound.png").stat().st_size > 0
