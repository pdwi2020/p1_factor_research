from __future__ import annotations

import pandas as pd
from pandas.testing import assert_frame_equal

from p1.panel import (
    UNSCREENED_PANEL_FILENAME,
    build_price_panel,
    compute_liquidity_eligibility,
    daily_eligible_count,
    detect_bad_prints,
    exclude_bad_print_prices,
    first_date_distribution,
    load_panel,
    panel_coverage_by_year,
    panel_first_dates,
    trim_incomplete_final_dates,
    write_panel_diagnostics,
)


def _history_frame(ticker: str, periods: int = 5) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=periods, freq="D", name="date")
    base = float(sum(ord(char) for char in ticker) % 10)
    return pd.DataFrame(
        {
            "open": [100.0 + base + offset for offset in range(periods)],
            "high": [101.0 + base + offset for offset in range(periods)],
            "low": [99.0 + base + offset for offset in range(periods)],
            "close": [100.5 + base + offset for offset in range(periods)],
            "adj_close": [100.25 + base + offset for offset in range(periods)],
            "raw_close": [100.5 + base + offset for offset in range(periods)],
            "volume": [1_000_000 + offset for offset in range(periods)],
        },
        index=index,
    )


class FakeResilientYFinance:
    def __init__(self, histories: dict[str, pd.DataFrame]) -> None:
        self.histories = histories

    def download_one(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        return self.histories.get(ticker, pd.DataFrame())


def _price_rows(cases: dict[str, tuple[list[float], list[float]]]) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=3 * len(cases), freq="D")
    rows: list[dict[str, object]] = []
    for offset, (ticker, (prices, volumes)) in enumerate(cases.items()):
        for date, price, volume in zip(dates[offset * 3 : offset * 3 + 3], prices, volumes, strict=True):
            rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "adj_close": price,
                    "volume": volume,
                }
            )
    return pd.DataFrame(rows)


def test_build_panel_assembles_long_and_wide(tmp_path) -> None:
    tickers = ["AAPL", "MSFT", "NVDA"]
    client = FakeResilientYFinance({ticker: _history_frame(ticker) for ticker in tickers})

    result = build_price_panel(tickers, "2024-01-01", "2024-01-05", client, tmp_path)
    long_panel = pd.read_parquet(tmp_path / "panel_long.parquet")
    unscreened = pd.read_parquet(tmp_path / UNSCREENED_PANEL_FILENAME)
    wide_panel = pd.read_parquet(tmp_path / "panel_adj_close.parquet")

    assert result["stats"] == {"requested": 3, "successful": 3, "failed": 0}
    assert result["failed_tickers"] == []
    assert len(long_panel) == 15
    assert_frame_equal(unscreened, long_panel)
    assert wide_panel.shape == (5, 3)
    assert wide_panel.columns.tolist() == tickers


def test_build_panel_handles_empty_tickers(tmp_path) -> None:
    client = FakeResilientYFinance({"AAPL": _history_frame("AAPL"), "MISS": pd.DataFrame()})

    result = build_price_panel(["AAPL", "MISS"], "2024-01-01", "2024-01-05", client, tmp_path)
    long_panel = pd.read_parquet(tmp_path / "panel_long.parquet")
    wide_panel = pd.read_parquet(tmp_path / "panel_adj_close.parquet")

    assert result["stats"] == {"requested": 2, "successful": 1, "failed": 1}
    assert result["failed_tickers"] == ["MISS"]
    assert set(long_panel["ticker"]) == {"AAPL"}
    assert wide_panel.columns.tolist() == ["AAPL"]


def test_build_panel_drops_incomplete_trailing_date(tmp_path) -> None:
    histories = {
        "AAPL": _history_frame("AAPL"),
        "MSFT": _history_frame("MSFT").iloc[:-1],
    }

    result = build_price_panel(
        ["AAPL", "MSFT"],
        "2024-01-01",
        "2024-01-05",
        FakeResilientYFinance(histories),
        tmp_path,
    )
    long_panel = pd.read_parquet(tmp_path / UNSCREENED_PANEL_FILENAME)

    assert result["dropped_final_dates"] == ["2024-01-05"]
    assert long_panel["date"].max() == pd.Timestamp("2024-01-04")
    assert long_panel.groupby("date")["ticker"].nunique().iloc[-1] == 2


def test_trim_incomplete_final_dates_validates_threshold() -> None:
    with pd.option_context("mode.chained_assignment", None):
        panel = _history_frame("AAPL").reset_index()
        panel.insert(1, "ticker", "AAPL")

    trimmed, dropped = trim_incomplete_final_dates(panel, expected_names=1)

    assert_frame_equal(trimmed, panel)
    assert dropped == []


def test_bad_print_detection_and_exclusion() -> None:
    panel = _price_rows(
        {
            "SPLIT": ([10.0, 20.0, 20.0], [1_000.0, 500.0, 500.0]),
            "SPIKE": ([10.0, 16.0, 10.0], [1_000.0, 1_000.0, 1_000.0]),
            "INF": ([10.0, float("inf"), 10.0], [1_000.0, 1_000.0, 1_000.0]),
            "REVIEW": ([10.0, 25.0, 25.0], [1_000.0, 1_000.0, 1_000.0]),
        }
    )

    flags = detect_bad_prints(panel)
    cleaned = exclude_bad_print_prices(panel, flags)

    assert flags.groupby("ticker")["flag_type"].first().to_dict() == {
        "INF": "non_finite_return",
        "REVIEW": "large_positive_return_review",
        "SPIKE": "spike_and_revert",
        "SPLIT": "split_boundary",
    }
    excluded = flags.loc[flags["action"].eq("exclude"), ["date", "ticker"]]
    for row in excluded.itertuples(index=False):
        actual = cleaned.loc[
            cleaned["date"].eq(row.date) & cleaned["ticker"].eq(row.ticker),
            ["open", "high", "low", "close", "adj_close"],
        ]
        assert actual.isna().all().all()
    review_date = flags.loc[flags["action"].eq("review"), "date"].iloc[0]
    assert cleaned.loc[cleaned["date"].eq(review_date), "adj_close"].notna().all()


def test_split_boundary_requires_split_evidence() -> None:
    # CRASH is a genuine -60% day on 2.3x volume; LISTED has a vendor-listed split on
    # its jump day; THIRD jumps by a standard 1:3 factor with no listing.
    panel = _price_rows(
        {
            "CRASH": ([10.0, 4.0, 4.2], [1_000.0, 2_300.0, 2_000.0]),
            "LISTED": ([100.0, 36.0, 36.0], [1_000.0, 2_780.0, 2_780.0]),
            "THIRD": ([30.0, 10.0, 10.0], [1_000.0, 3_000.0, 3_000.0]),
        }
    )
    listed_jump = panel.loc[panel["ticker"].eq("LISTED"), "date"].iloc[1]

    flags = detect_bad_prints(panel, split_dates={"CRASH": [], "LISTED": [listed_jump]})
    cleaned = exclude_bad_print_prices(panel, flags)

    outcome = flags.set_index("ticker")[["flag_type", "action"]]
    assert outcome.loc["CRASH"].tolist() == ["large_move_review", "review"]
    assert outcome.loc["LISTED"].tolist() == ["split_boundary", "exclude"]
    assert outcome.loc["THIRD"].tolist() == ["split_boundary", "exclude"]
    assert cleaned.loc[cleaned["ticker"].eq("CRASH"), "adj_close"].notna().all()
    assert cleaned["adj_close"].isna().sum() == 2


def test_load_panel_roundtrip(tmp_path) -> None:
    tickers = ["AAPL", "MSFT"]
    client = FakeResilientYFinance({ticker: _history_frame(ticker) for ticker in tickers})

    build_price_panel(tickers, "2024-01-01", "2024-01-05", client, tmp_path)
    loaded_long, loaded_wide = load_panel(tmp_path)

    expected_long = pd.read_parquet(tmp_path / "panel_long.parquet")
    expected_long["date"] = pd.to_datetime(expected_long["date"])
    expected_wide = pd.read_parquet(tmp_path / "panel_adj_close.parquet")
    expected_wide.index = pd.to_datetime(expected_wide.index)
    expected_wide.index.name = "date"

    assert_frame_equal(loaded_long, expected_long)
    assert_frame_equal(loaded_wide, expected_wide)


def test_panel_coverage_and_first_date_distribution() -> None:
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-12-31", "2021-01-04", "2021-01-04"]),
            "ticker": ["OLD", "OLD", "NEW"],
            "adj_close": [10.0, 11.0, 20.0],
        }
    )

    coverage = panel_coverage_by_year(panel, start="2020-01-01", end="2022-12-31")
    first_dates = panel_first_dates(panel)
    distribution = first_date_distribution(first_dates)

    assert coverage.to_dict(orient="records") == [
        {"year": 2020, "names_with_data": 1},
        {"year": 2021, "names_with_data": 2},
        {"year": 2022, "names_with_data": 0},
    ]
    assert first_dates.set_index("ticker")["first_date"].to_dict() == {
        "NEW": pd.Timestamp("2021-01-04"),
        "OLD": pd.Timestamp("2020-12-31"),
    }
    assert distribution.to_dict(orient="records") == [
        {"first_year": 2020, "names": 1},
        {"first_year": 2021, "names": 1},
    ]


def test_liquidity_eligibility_is_trailing_only() -> None:
    dates = pd.date_range("2024-01-01", periods=25, freq="D")
    panel = pd.DataFrame(
        {
            "date": dates,
            "ticker": "TEST",
            "adj_close": 10.0,
            "close": 10.0,
            "raw_close": 10.0,
            "volume": 600_000.0,
        }
    )
    original = compute_liquidity_eligibility(panel)
    changed = panel.copy()
    changed.loc[24, "volume"] = 1.0
    revised = compute_liquidity_eligibility(changed)

    assert not original.loc[:18, "eligible"].any()
    assert original.loc[19:, "eligible"].all()
    assert_frame_equal(original.loc[:23], revised.loc[:23])
    counts = daily_eligible_count(original)
    assert counts.loc[18, "eligible_names"] == 0
    assert counts.loc[19, "eligible_names"] == 1


def test_liquidity_eligibility_uses_raw_close_threshold() -> None:
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "ticker": "TEST",
            "adj_close": [2.0, 20.0],
            "close": [2.0, 20.0],
            "raw_close": [20.0, 2.0],
            "volume": 1_000_000.0,
        }
    )

    result = compute_liquidity_eligibility(
        panel,
        min_price=5.0,
        min_average_dollar_volume=1.0,
        window=1,
    )

    assert result["eligible"].tolist() == [True, False]


def test_liquidity_dollar_volume_is_continuous_across_splits() -> None:
    # FWD splits 4:1 and REV reverse-splits 1:10 on the third day. Both trade
    # $100,000 a day; the vendor close and volume are split-adjusted and flat.
    dates = pd.bdate_range("2024-01-02", periods=5)
    panel = pd.concat(
        [
            pd.DataFrame(
                {"date": dates, "ticker": "FWD", "close": 25.0, "volume": 4_000.0,
                 "raw_close": [100.0, 100.0, 25.0, 25.0, 25.0]}
            ),
            pd.DataFrame(
                {"date": dates, "ticker": "REV", "close": 20.0, "volume": 5_000.0,
                 "raw_close": [2.0, 2.0, 20.0, 20.0, 20.0]}
            ),
        ],
        ignore_index=True,
    )

    result = compute_liquidity_eligibility(
        panel,
        min_price=5.0,
        min_average_dollar_volume=50_000.0,
        window=2,
    )

    average = result["average_dollar_volume_20d"].dropna()
    assert average.tolist() == [100_000.0] * 8
    assert result.loc[result["ticker"].eq("REV"), "eligible"].tolist() == [False, False, True, True, True]


def test_write_panel_diagnostics_creates_expected_outputs(tmp_path) -> None:
    panel = _history_frame("AAPL", periods=20).reset_index()
    panel.insert(1, "ticker", "AAPL")

    report = write_panel_diagnostics(panel, tmp_path, "2024-01-01", "2024-12-31")

    assert report["panel_rows"] == 20
    assert report["names_with_data"] == 1
    assert (tmp_path / "coverage_report.json").exists()
    assert (tmp_path / "coverage_by_year.csv").exists()
    assert (tmp_path / "first_dates.csv").exists()
    assert (tmp_path / "first_date_distribution.csv").exists()
    assert (tmp_path / "eligible_count.csv").exists()
    assert (tmp_path / "bad_prints.csv").exists()
    assert report["bad_prints"]["rows"] == 0
