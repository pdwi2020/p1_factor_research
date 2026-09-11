"""Real-network soak: pull 100 S&P large-caps, 2 years, cache to data/cache/yfinance.

Usage: python scripts/soak_100.py

Resumable. Re-run after a crash; completed tickers are skipped.
"""
from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from p1.yf_resilient import ResilientYFinance  # noqa: E402


TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "AMZN",
    "META",
    "TSLA",
    "BRK-B",
    "LLY",
    "AVGO",
    "V",
    "JPM",
    "WMT",
    "XOM",
    "UNH",
    "MA",
    "PG",
    "ORCL",
    "JNJ",
    "HD",
    "COST",
    "ABBV",
    "BAC",
    "CRM",
    "MRK",
    "CVX",
    "KO",
    "NFLX",
    "AMD",
    "PEP",
    "ADBE",
    "TMO",
    "QCOM",
    "ACN",
    "MCD",
    "LIN",
    "DHR",
    "ABT",
    "WFC",
    "CSCO",
    "NKE",
    "TXN",
    "IBM",
    "VZ",
    "INTU",
    "PM",
    "DIS",
    "GE",
    "AMGN",
    "INTC",
    "UNP",
    "UPS",
    "CAT",
    "LOW",
    "MS",
    "NEE",
    "COP",
    "HON",
    "BMY",
    "AXP",
    "RTX",
    "PFE",
    "SPGI",
    "AMAT",
    "T",
    "GS",
    "ISRG",
    "BLK",
    "DE",
    "LMT",
    "NOW",
    "PLD",
    "C",
    "BA",
    "SYK",
    "BKNG",
    "MDT",
    "MDLZ",
    "GILD",
    "TJX",
    "AMT",
    "ADP",
    "SBUX",
    "VRTX",
    "CB",
    "ETN",
    "SCHW",
    "ELV",
    "MMC",
    "LRCX",
    "ADI",
    "CI",
    "REGN",
    "ZTS",
    "SO",
    "BX",
    "FI",
    "KLAC",
    "BDX",
    "DUK",
]


def _normalise_ticker(ticker: str) -> str:
    return str(ticker).strip().upper().replace(".", "-")


def _cache_size_mb(cache_dir: Path) -> float:
    total_bytes = sum(path.stat().st_size for path in cache_dir.rglob("*") if path.is_file())
    return total_bytes / (1024 * 1024)


def main() -> int:
    today = date.today()
    start_date = (pd.Timestamp(today) - pd.DateOffset(years=2)).date()
    cache_dir = ROOT / "data" / "cache" / "yfinance"
    client = ResilientYFinance(
        cache_dir=cache_dir,
        per_host_rate_limit_sec=1.0,
        max_retries=8,
        backoff_cap_sec=1800.0,
    )

    started = time.monotonic()
    try:
        client.download_many(TICKERS, start=start_date.isoformat(), end=today.isoformat(), resume=True)
    except KeyboardInterrupt:
        pass

    elapsed = time.monotonic() - started
    requested = [_normalise_ticker(ticker) for ticker in TICKERS]
    successes = sum(1 for ticker in requested if ticker in client.progress["successes"])
    permanent_failures = sorted(ticker for ticker in requested if ticker in client.progress["permanent_failures"])
    rate_limit_retries = sum(int(client.progress["rate_limit_attempts"].get(ticker, 0)) for ticker in requested)
    status = "SOAK_OK" if successes >= 95 else "SOAK_DEGRADED"

    print("SOAK REPORT")
    print(f"tickers_requested: {len(TICKERS)}")
    print(f"successes: {successes}")
    print(f"permanent_failures: {permanent_failures}")
    print(f"rate_limit_retries: {rate_limit_retries}")
    print(f"elapsed_sec: {elapsed:.2f}")
    print(f"cache_size_mb: {_cache_size_mb(cache_dir):.2f}")
    print(status)

    return 0 if status == "SOAK_OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
