from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from p1.yf_resilient import ResilientYFinance


LOGGER = logging.getLogger(__name__)
LONG_PANEL_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
PRICE_COLUMNS = LONG_PANEL_COLUMNS[2:]


def _empty_long_panel() -> pd.DataFrame:
    """Build an empty long-form panel with stable dtypes."""
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            "ticker": pd.Series(dtype="object"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "adj_close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        },
        columns=LONG_PANEL_COLUMNS,
    )


def _empty_adj_close_panel() -> pd.DataFrame:
    """Build an empty wide panel indexed by date."""
    return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))


def build_price_panel(
    tickers: list[str],
    start: str,
    end: str,
    resilient_client: ResilientYFinance,
    parquet_out: Path,
) -> dict[str, dict]:
    """Download one ticker at a time, then persist long-form and wide parquet panels."""
    parquet_dir = Path(parquet_out)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    long_frames: list[pd.DataFrame] = []
    successful_tickers: list[str] = []
    failed_tickers: list[str] = []

    for ticker in tickers:
        try:
            history = resilient_client.download_one(ticker, start, end)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - continue building when a single ticker blows up.
            LOGGER.warning("Panel build failed for %s: %s", ticker, exc)
            failed_tickers.append(ticker)
            continue

        if history.empty:
            failed_tickers.append(ticker)
            continue

        frame = history.copy()
        if not isinstance(frame.index, pd.DatetimeIndex):
            frame.index = pd.to_datetime(frame.index)
        frame.index = frame.index.tz_localize(None) if frame.index.tz is not None else frame.index
        frame.index.name = "date"
        long_frame = frame.reindex(columns=PRICE_COLUMNS).reset_index()
        long_frame.insert(1, "ticker", ticker)
        long_frames.append(long_frame[LONG_PANEL_COLUMNS])
        successful_tickers.append(ticker)

    long_panel = pd.concat(long_frames, ignore_index=True) if long_frames else _empty_long_panel()
    adj_close_wide = _empty_adj_close_panel()
    if not long_panel.empty:
        adj_close_wide = long_panel.pivot(index="date", columns="ticker", values="adj_close")
        adj_close_wide = adj_close_wide.reindex(columns=successful_tickers)
        adj_close_wide.index.name = "date"

    long_panel.to_parquet(parquet_dir / "panel_long.parquet", index=False)
    adj_close_wide.to_parquet(parquet_dir / "panel_adj_close.parquet")

    return {
        "stats": {
            "requested": len(tickers),
            "successful": len(successful_tickers),
            "failed": len(failed_tickers),
        },
        "failed_tickers": failed_tickers,
    }


def load_panel(parquet_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the long-form and wide parquet panels from disk."""
    parquet_path = Path(parquet_dir)
    long_panel = pd.read_parquet(parquet_path / "panel_long.parquet")
    if "date" in long_panel.columns:
        long_panel["date"] = pd.to_datetime(long_panel["date"])

    adj_close_wide = pd.read_parquet(parquet_path / "panel_adj_close.parquet")
    if not isinstance(adj_close_wide.index, pd.DatetimeIndex):
        adj_close_wide.index = pd.to_datetime(adj_close_wide.index)
    adj_close_wide.index.name = "date"
    return long_panel, adj_close_wide


__all__ = ["build_price_panel", "load_panel"]
