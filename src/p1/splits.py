from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from p1.panel import (
    UNSCREENED_PANEL_FILENAME,
    detect_bad_prints,
    exclude_bad_print_prices,
    write_panel_diagnostics,
    write_price_panels,
)


LOGGER = logging.getLogger(__name__)
SPLIT_COLUMNS = ["date", "ratio"]


def _cache_path(cache_dir: Path, ticker: str) -> Path:
    safe_ticker = ticker.replace("/", "-")
    return Path(cache_dir) / f"{safe_ticker}.csv"


def normalize_split_history(values: pd.Series) -> pd.DataFrame:
    """Normalize a split series into date and ratio columns."""
    if values.empty:
        return pd.DataFrame(columns=SPLIT_COLUMNS)
    frame = values.rename("ratio").reset_index()
    frame.columns = SPLIT_COLUMNS
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.tz_localize(None).dt.normalize()
    frame["ratio"] = pd.to_numeric(frame["ratio"], errors="coerce")
    return (
        frame.loc[frame["ratio"].gt(0.0) & np.isfinite(frame["ratio"])]
        .groupby("date", as_index=False, sort=True)["ratio"]
        .prod()
    )


def download_split_histories(
    tickers: list[str],
    cache_dir: Path,
    *,
    max_workers: int = 8,
) -> dict[str, int]:
    """Download and cache split histories, resuming from existing files."""
    destination = Path(cache_dir)
    destination.mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(str(ticker) for ticker in tickers))
    pending = [ticker for ticker in unique if not _cache_path(destination, ticker).exists()]
    failures: dict[str, str] = {}

    def fetch(ticker: str) -> tuple[str, int]:
        history = normalize_split_history(yf.Ticker(ticker).splits)
        path = _cache_path(destination, ticker)
        temporary = path.with_suffix(".csv.tmp")
        history.to_csv(temporary, index=False)
        temporary.replace(path)
        return ticker, len(history)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch, ticker): ticker for ticker in pending}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - collect all failed downloads.
                failures[ticker] = str(exc)
                LOGGER.warning("Split download failed for %s: %s", ticker, exc)
    if failures:
        examples = ", ".join(f"{ticker}: {message}" for ticker, message in list(failures.items())[:5])
        raise RuntimeError(f"split downloads failed for {len(failures)} names ({examples})")
    return {"requested": len(unique), "cached": len(unique) - len(pending), "downloaded": len(pending)}


def load_split_history(cache_dir: Path, ticker: str) -> pd.Series:
    """Load one cached split history."""
    path = _cache_path(cache_dir, ticker)
    if not path.exists():
        raise FileNotFoundError(f"missing split history for {ticker}: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        return pd.Series(dtype="float64", name="ratio")
    missing = set(SPLIT_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"split cache for {ticker} missing columns: {sorted(missing)}")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["date"]), name="date")
    ratios = pd.to_numeric(frame["ratio"], errors="coerce")
    if ratios.isna().any() or ratios.le(0.0).any():
        raise ValueError(f"split cache for {ticker} contains invalid ratios")
    return pd.Series(ratios.to_numpy(dtype=float), index=dates, name="ratio")


def raw_close_from_splits(close: pd.Series, splits: pd.Series) -> pd.Series:
    """Undo splits after each observation to recover its traded close."""
    prices = pd.to_numeric(close, errors="coerce")
    if splits.empty:
        return prices.rename("raw_close")
    events = splits.groupby(pd.DatetimeIndex(splits.index).normalize()).prod().sort_index()
    event_dates = events.index.to_numpy(dtype="datetime64[ns]")
    ratios = events.to_numpy(dtype=float)
    suffix_products = np.cumprod(ratios[::-1])[::-1]
    price_dates = pd.DatetimeIndex(prices.index).normalize().to_numpy(dtype="datetime64[ns]")
    positions = np.searchsorted(event_dates, price_dates, side="right")
    factors = np.ones(len(prices), dtype=float)
    valid = positions < len(suffix_products)
    factors[valid] = suffix_products[positions[valid]]
    return pd.Series(prices.to_numpy(dtype=float) * factors, index=prices.index, name="raw_close")


def add_raw_close(long_panel: pd.DataFrame, split_dir: Path) -> pd.DataFrame:
    """Add traded closes to a long panel from cached split histories."""
    required = {"date", "ticker", "close"}
    missing = required.difference(long_panel.columns)
    if missing:
        raise ValueError(f"panel missing raw-close inputs: {sorted(missing)}")
    frame = long_panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["ticker"] = frame["ticker"].astype(str)
    frame = frame.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    raw = pd.Series(np.nan, index=frame.index, dtype=float)
    for ticker, indices in frame.groupby("ticker", sort=False).groups.items():
        group = frame.loc[indices].set_index("date")
        raw.loc[indices] = raw_close_from_splits(
            group["close"],
            load_split_history(split_dir, str(ticker)),
        ).to_numpy()
    frame["raw_close"] = raw
    return frame


def enrich_panel(panel_dir: Path, split_dir: Path) -> pd.DataFrame:
    """Add traded closes, screen bad prints with split histories, and write the study panels.

    The unscreened panel written by the builder is the input, so rerunning this
    step always starts from the same source rows.
    """
    panel_path = Path(panel_dir)
    source = panel_path / UNSCREENED_PANEL_FILENAME
    if not source.exists():
        raise FileNotFoundError(f"missing unscreened panel {source}; run make panel-long first")
    frame = add_raw_close(pd.read_parquet(source), split_dir)
    split_dates = {
        ticker: load_split_history(split_dir, ticker).index for ticker in frame["ticker"].unique()
    }
    bad_prints = detect_bad_prints(frame, split_dates=split_dates)
    screened = exclude_bad_print_prices(frame, bad_prints)
    write_price_panels(screened, panel_path)

    valid_dates = pd.to_datetime(screened["date"]).dropna()
    write_panel_diagnostics(
        screened,
        panel_path,
        valid_dates.min().date().isoformat(),
        valid_dates.max().date().isoformat(),
        bad_prints=bad_prints,
    )
    return screened


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache split histories, add traded closes, and screen the panel for bad prints."
    )
    parser.add_argument("--panel-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--max-workers", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    panel = pd.read_parquet(args.panel_dir / UNSCREENED_PANEL_FILENAME, columns=["ticker"])
    tickers = panel["ticker"].dropna().astype(str).drop_duplicates().tolist()
    result = download_split_histories(tickers, args.out_dir, max_workers=args.max_workers)
    frame = enrich_panel(args.panel_dir, args.out_dir)
    print(f"split histories: {result}")
    print(f"raw-close rows: {frame['raw_close'].notna().sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "add_raw_close",
    "download_split_histories",
    "enrich_panel",
    "load_split_history",
    "main",
    "normalize_split_history",
    "raw_close_from_splits",
]
