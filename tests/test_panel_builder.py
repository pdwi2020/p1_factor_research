from __future__ import annotations

import pandas as pd
from pandas.testing import assert_frame_equal

from p1.panel import build_price_panel, load_panel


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
            "volume": [1_000_000 + offset for offset in range(periods)],
        },
        index=index,
    )


class FakeResilientYFinance:
    def __init__(self, histories: dict[str, pd.DataFrame]) -> None:
        self.histories = histories

    def download_one(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        return self.histories.get(ticker, pd.DataFrame())


def test_build_panel_assembles_long_and_wide(tmp_path) -> None:
    tickers = ["AAPL", "MSFT", "NVDA"]
    client = FakeResilientYFinance({ticker: _history_frame(ticker) for ticker in tickers})

    result = build_price_panel(tickers, "2024-01-01", "2024-01-05", client, tmp_path)
    long_panel = pd.read_parquet(tmp_path / "panel_long.parquet")
    wide_panel = pd.read_parquet(tmp_path / "panel_adj_close.parquet")

    assert result["stats"] == {"requested": 3, "successful": 3, "failed": 0}
    assert result["failed_tickers"] == []
    assert len(long_panel) == 15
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
