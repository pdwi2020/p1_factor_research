from __future__ import annotations

import io
import logging

import numpy as np
import pandas as pd
import requests


LOGGER = logging.getLogger(__name__)
IWV_HOLDINGS_URL = (
    "https://www.ishares.com/us/products/239714/ishares-russell-3000-etf/"
    "latest-holdings.csv"
)
SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
UNIVERSE_COLUMNS = ["ticker", "name", "sector", "weight_pct", "shares"]


def _flatten_columns(columns: pd.Index) -> list[str]:
    """Flatten MultiIndex headers by keeping the last non-empty label."""
    flattened: list[str] = []
    for column in columns:
        if isinstance(column, tuple):
            parts = [
                str(part).strip()
                for part in column
                if str(part).strip() and not str(part).startswith("Unnamed")
            ]
            flattened.append(parts[-1] if parts else str(column[-1]).strip())
        else:
            flattened.append(str(column).strip())
    return flattened


def _normalise_ticker(ticker: object) -> str:
    """Convert a raw symbol to the canonical yfinance-compatible format."""
    if ticker is None or pd.isna(ticker):
        return ""
    return str(ticker).strip().upper().replace(".", "-").replace(" ", "-")


def normalize_tickers(tickers: list[str]) -> list[str]:
    """Uppercase, trim, dot-normalise, and deduplicate while preserving order."""
    normalized: list[str] = []
    seen: set[str] = set()
    for ticker in tickers:
        symbol = _normalise_ticker(ticker)
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        normalized.append(symbol)
    return normalized


def fetch_ishares_iwv_holdings() -> pd.DataFrame:
    """Fetch and normalise the iShares IWV holdings export."""
    try:
        response = requests.get(IWV_HOLDINGS_URL, headers={"Accept": "text/csv"}, timeout=30)
    except requests.RequestException as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code is not None:
            raise RuntimeError(f"IWV holdings HTTP {status_code}") from exc
        raise RuntimeError(f"IWV holdings request failed: {exc}") from exc

    if response.status_code != 200:
        raise RuntimeError(f"IWV holdings HTTP {response.status_code}")

    lines = response.text.splitlines()
    header_index = next(
        (index for index, line in enumerate(lines) if line.lstrip("\ufeff").startswith("Ticker,")),
        None,
    )
    if header_index is None:
        raise RuntimeError("IWV holdings parse failed: holdings header not found")

    try:
        holdings = pd.read_csv(io.StringIO("\n".join(lines[header_index:])))
    except Exception as exc:  # noqa: BLE001 - parse boundary should surface a clean error.
        raise RuntimeError(f"IWV holdings parse failed: {exc}") from exc

    holdings.columns = [str(column).strip() for column in holdings.columns]
    shares_column = next((column for column in ("Quantity", "Shares") if column in holdings.columns), None)
    required = {"Ticker", "Name", "Sector", "Asset Class", "Weight (%)"}
    missing = sorted(required.difference(holdings.columns))
    if shares_column is None:
        missing.append("Quantity or Shares")
    if missing:
        raise RuntimeError(f"IWV holdings schema mismatch: missing columns {missing}")

    asset_class = holdings["Asset Class"].astype("string").fillna("").str.strip()
    ticker = holdings["Ticker"].astype("string").fillna("").str.strip()
    filtered = holdings.loc[(asset_class == "Equity") & ticker.ne("")].copy()

    return pd.DataFrame(
        {
            "ticker": filtered["Ticker"].map(_normalise_ticker),
            "name": filtered["Name"].astype("string").fillna("").str.strip(),
            "sector": filtered["Sector"].astype("string").fillna("").str.strip(),
            "weight_pct": pd.to_numeric(
                filtered["Weight (%)"].astype("string").str.replace(",", "", regex=False),
                errors="coerce",
            ),
            "shares": pd.to_numeric(
                filtered[shares_column].astype("string").str.replace(",", "", regex=False),
                errors="coerce",
            ),
        },
        columns=UNIVERSE_COLUMNS,
    ).reset_index(drop=True)


def fetch_sp500_from_wikipedia() -> pd.DataFrame:
    """Fetch and normalise the S&P 500 constituents table from Wikipedia."""
    response = requests.get(
        SP500_WIKI_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; p1-factor-research/1.0)"},
        timeout=30,
    )
    tables = pd.read_html(io.StringIO(response.text))
    if not tables:
        raise RuntimeError("S&P 500 source returned no tables")

    table = tables[0].copy()
    table.columns = _flatten_columns(table.columns)
    required = {"Symbol", "Security", "GICS Sector"}
    missing = required.difference(table.columns)
    if missing:
        raise RuntimeError(f"S&P 500 schema mismatch: missing columns {sorted(missing)}")

    symbols = table["Symbol"].astype("string").fillna("").str.strip().str.replace(".", "-", regex=False)
    output = pd.DataFrame(
        {
            "ticker": symbols,
            "name": table["Security"].astype("string").fillna("").str.strip(),
            "sector": table["GICS Sector"].astype("string").fillna("").str.strip(),
            "weight_pct": np.nan,
            "shares": np.nan,
        },
        columns=UNIVERSE_COLUMNS,
    )
    return output.loc[output["ticker"].ne("")].reset_index(drop=True)


def get_universe(source: str = "iwv", fallback: bool = True) -> pd.DataFrame:
    """Fetch the requested universe, with optional fallback from IWV to S&P 500."""
    if source not in {"iwv", "sp500"}:
        raise ValueError("source must be one of: iwv, sp500")

    if source == "sp500":
        return fetch_sp500_from_wikipedia()

    try:
        return fetch_ishares_iwv_holdings()
    except Exception as exc:  # noqa: BLE001 - fallback should trigger on any IWV failure.
        if not fallback:
            raise
        LOGGER.warning("IWV universe fetch failed (%s); falling back to S&P 500", exc)
        return fetch_sp500_from_wikipedia()


__all__ = [
    "fetch_ishares_iwv_holdings",
    "fetch_sp500_from_wikipedia",
    "get_universe",
    "normalize_tickers",
]
