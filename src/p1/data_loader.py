from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from pandas.tseries.offsets import BDay
from rich.console import Console
from rich.progress import track

from .config import load_config
from .universe import Universe


COMPANY_FACT_TAGS = {
    "current_assets": ["AssetsCurrent"],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "current_liabilities": ["LiabilitiesCurrent"],
    "short_term_debt": [
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "LongTermDebtCurrent",
        "ShortTermBorrowings",
        "ShortTermDebt",
        "CommercialPaper",
    ],
    "taxes_payable": ["TaxesPayableCurrent"],
    "depreciation": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "Depreciation",
    ],
    "total_assets": ["Assets"],
}


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def _write_json(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _read_cached(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_parquet(path)
    return None


def _normalise_ticker(symbol: str) -> str:
    return str(symbol).strip().upper().replace(".", "-")


def next_business_day(value: str | pd.Timestamp) -> pd.Timestamp:
    return (pd.Timestamp(value).normalize() + BDay(1)).normalize()


def _session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "application/json, text/plain, */*",
            "Accept-Encoding": "gzip, deflate",
        }
    )
    return session


def _get_json(session: requests.Session, url: str, retries: int = 4) -> dict:
    for attempt in range(retries):
        response = session.get(url, timeout=30)
        if response.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        response.raise_for_status()
        return response.json()
    response.raise_for_status()
    return {}


def _chunked(items: Iterable[str], size: int) -> Iterable[list[str]]:
    batch: list[str] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _coerce_history(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        panel = raw.stack(level=1, future_stack=True).rename_axis(index=["date", "ticker"])
        panel.columns = [str(col).strip().lower().replace(" ", "_") for col in panel.columns]
        return panel.sort_index()

    frame = raw.copy()
    frame.columns = [str(col).strip().lower().replace(" ", "_") for col in frame.columns]
    frame["ticker"] = tickers[0]
    return frame.reset_index().rename(columns={"Date": "date"}).set_index(["date", "ticker"]).sort_index()


def _downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for column in result.select_dtypes(include=["float64"]).columns:
        result[column] = result[column].astype("float32")
    for column in result.select_dtypes(include=["int64"]).columns:
        result[column] = pd.to_numeric(result[column], downcast="integer")
    return result


def fetch_exchange_directory(config: dict) -> pd.DataFrame:
    cache_path = config["cache_dir"] / "exchange_directory.parquet"
    cached = _read_cached(cache_path)
    if cached is not None:
        return cached

    session = _session(config["user_agent"])
    payload = _get_json(session, config["universe_source_url"])
    frame = pd.DataFrame(payload.get("data", []), columns=payload.get("fields", []))

    rename_map = {"cik": "cik", "ticker": "ticker", "exchange": "exchange", "name": "name", "title": "name"}
    frame = frame.rename(columns={k: v for k, v in rename_map.items() if k in frame.columns})
    frame["ticker"] = frame["ticker"].map(_normalise_ticker)
    frame["cik"] = pd.to_numeric(frame["cik"], errors="coerce").astype("Int64")
    if "name" not in frame.columns:
        frame["name"] = frame["ticker"]

    exclusions = ("ETF", "TRUST", "FUND", "ETN", "HOLDINGS", "ACQUISITION", "WARRANT")
    mask = ~frame["name"].astype(str).str.upper().str.contains("|".join(exclusions), na=False)
    frame = frame.loc[mask, ["ticker", "exchange", "cik", "name"]].dropna(subset=["ticker", "exchange", "cik"])
    frame = frame.loc[frame["exchange"].isin(config["exchanges"])].drop_duplicates(subset=["ticker"]).sort_values("ticker")

    _write_parquet(frame.reset_index(drop=True), cache_path)
    return frame.reset_index(drop=True)


def _latest_snapshot_for_batch(tickers: list[str], period: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        tickers=tickers,
        period=period,
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    panel = _coerce_history(raw, tickers)
    if panel.empty:
        return pd.DataFrame(columns=["ticker", "price", "adtv_m"])

    close_col = "adj_close" if "adj_close" in panel.columns else "close"
    if close_col not in panel.columns or "volume" not in panel.columns:
        return pd.DataFrame(columns=["ticker", "price", "adtv_m"])

    panel["adtv_m"] = (
        (panel[close_col] * panel["volume"])
        .groupby(level="ticker")
        .rolling(window=20, min_periods=5)
        .mean()
        .droplevel(0)
        / 1_000_000
    )
    latest = panel.reset_index().sort_values("date").groupby("ticker").tail(1)
    return latest[["ticker", close_col, "adtv_m"]].rename(columns={close_col: "price"})


def fetch_recent_market_snapshot(seed_universe: pd.DataFrame, config: dict) -> pd.DataFrame:
    cache_path = config["cache_dir"] / "market_snapshot.parquet"
    cached = _read_cached(cache_path)
    if cached is not None:
        return cached

    rows: list[pd.DataFrame] = []
    tickers = seed_universe["ticker"].tolist()
    for batch in track(list(_chunked(tickers, config["price_batch_size"])), description="Downloading market snapshot"):
        snapshot = _latest_snapshot_for_batch(batch, config["snapshot_period"])
        if not snapshot.empty:
            rows.append(snapshot)

    snapshot = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ticker", "price", "adtv_m"])
    snapshot = snapshot.drop_duplicates(subset=["ticker"], keep="last")
    _write_parquet(_downcast_numeric(snapshot), cache_path)
    return snapshot


def _fetch_market_cap(ticker: str) -> dict[str, object]:
    import yfinance as yf

    fast_info = {}
    try:
        fast_info = dict(yf.Ticker(ticker).fast_info)
    except Exception:
        fast_info = {}

    market_cap = fast_info.get("marketCap", fast_info.get("market_cap"))
    if market_cap is None:
        try:
            market_cap = yf.Ticker(ticker).info.get("marketCap")
        except Exception:
            market_cap = None

    return {"ticker": ticker, "market_cap_m": (float(market_cap) / 1_000_000.0) if market_cap else None}


def fetch_market_caps(tickers: Iterable[str], cache_dir: Path, workers: int) -> pd.DataFrame:
    cache_path = cache_dir / "market_caps.parquet"
    cached = _read_cached(cache_path)
    existing = cached.set_index("ticker") if cached is not None and not cached.empty else pd.DataFrame(columns=["market_cap_m"])

    target = pd.Index(sorted(set(map(_normalise_ticker, tickers))))
    missing = [ticker for ticker in target if ticker not in existing.index]
    rows: list[dict[str, object]] = []
    if missing:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_fetch_market_cap, ticker): ticker for ticker in missing}
            for future in track(as_completed(futures), total=len(futures), description="Fetching market caps"):
                try:
                    rows.append(future.result())
                except Exception:
                    rows.append({"ticker": futures[future], "market_cap_m": None})

    updates = pd.DataFrame(rows)
    combined = pd.concat([existing.reset_index(), updates], ignore_index=True) if rows else existing.reset_index()
    combined = combined.drop_duplicates(subset=["ticker"], keep="last").sort_values("ticker")
    _write_parquet(_downcast_numeric(combined), cache_path)
    return combined


def _fetch_submissions_metadata(row: pd.Series, config: dict) -> tuple[dict[str, object], list[dict[str, object]]]:
    session = _session(config["user_agent"])
    payload = _get_json(session, config["sec_submissions_url_template"].format(cik=int(row["cik"])))
    filings = payload.get("filings", {}).get("recent", {})
    forms = filings.get("form", [])
    filing_dates = filings.get("filingDate", [])
    report_dates = filings.get("reportDate", [])

    annual_records: list[dict[str, object]] = []
    for form, filing_date, report_date in zip(forms, filing_dates, report_dates, strict=False):
        if form not in {"10-K", "10-K/A"} or not report_date:
            continue
        annual_records.append(
            {
                "ticker": row["ticker"],
                "cik": int(row["cik"]),
                "form": form,
                "report_date": pd.Timestamp(report_date).normalize(),
                "filing_date": pd.Timestamp(filing_date).normalize(),
                "effective_date": next_business_day(filing_date),
            }
        )

    sector_record = {
        "ticker": row["ticker"],
        "cik": int(row["cik"]),
        "sector": payload.get("sicDescription") or "Unknown",
        "sic": payload.get("sic"),
    }
    return sector_record, annual_records


def fetch_sec_metadata(universe_df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    sector_cache = config["cache_dir"] / "sector_map.parquet"
    filing_cache = config["cache_dir"] / "filings_10k.parquet"
    sector_cached = _read_cached(sector_cache)
    filing_cached = _read_cached(filing_cache)
    if sector_cached is not None and filing_cached is not None:
        return sector_cached, filing_cached

    sector_rows: list[dict[str, object]] = []
    filing_rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=config["metadata_workers"]) as executor:
        futures = {
            executor.submit(_fetch_submissions_metadata, row, config): row["ticker"]
            for _, row in universe_df[["ticker", "cik"]].drop_duplicates().iterrows()
        }
        for future in track(as_completed(futures), total=len(futures), description="Fetching SEC metadata"):
            try:
                sector_record, annual_records = future.result()
            except Exception:
                sector_record, annual_records = {"ticker": futures[future], "sector": "Unknown", "sic": None}, []
            sector_rows.append(sector_record)
            filing_rows.extend(annual_records)

    sectors = pd.DataFrame(sector_rows)
    if sectors.empty:
        sectors = pd.DataFrame(columns=["ticker", "cik", "sector", "sic"])
    else:
        sectors = sectors.drop_duplicates(subset=["ticker"], keep="last").sort_values("ticker")

    filings = pd.DataFrame(filing_rows)
    if filings.empty:
        filings = pd.DataFrame(columns=["ticker", "cik", "form", "report_date", "filing_date", "effective_date"])
    else:
        filings = filings.drop_duplicates(subset=["ticker", "report_date"], keep="last").sort_values(["ticker", "report_date"])

    _write_parquet(sectors, sector_cache)
    _write_json({row["ticker"]: row["sector"] for _, row in sectors.iterrows()}, config["cache_dir"] / "sector_map.json")
    _write_parquet(filings, filing_cache)
    return sectors, filings


def bootstrap_universe(config: dict) -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    cache_path = config["cache_dir"] / "universe.parquet"
    cached = _read_cached(cache_path)
    if cached is not None and (config["cache_dir"] / "sector_map.json").exists():
        sector_map = json.loads((config["cache_dir"] / "sector_map.json").read_text())
        filings = _read_cached(config["cache_dir"] / "filings_10k.parquet")
        return cached, sector_map, filings if filings is not None else pd.DataFrame()

    seed_universe = fetch_exchange_directory(config)
    if config.get("seed_tickers"):
        seed_tickers = {_normalise_ticker(ticker) for ticker in config["seed_tickers"]}
        seed_universe = seed_universe.loc[seed_universe["ticker"].isin(seed_tickers)].reset_index(drop=True)
    elif config.get("universe_seed_limit"):
        seed_universe = seed_universe.head(int(config["universe_seed_limit"])).reset_index(drop=True)
    snapshot = fetch_recent_market_snapshot(seed_universe, config)
    liquid = seed_universe.merge(snapshot, on="ticker", how="inner")
    liquid = liquid.loc[(liquid["price"] >= config["min_price"]) & (liquid["adtv_m"] >= config["min_adtv_m"])].copy()

    market_caps = fetch_market_caps(liquid["ticker"], config["cache_dir"], workers=config["metadata_workers"])
    enriched = liquid.merge(market_caps, on="ticker", how="left")

    universe_filter = Universe(
        min_mktcap_m=config["min_market_cap_m"],
        min_price=config["min_price"],
        min_adtv_m=config["min_adtv_m"],
    )
    selected = universe_filter.filter(enriched)
    universe = enriched.loc[enriched["ticker"].isin(selected)].copy()
    universe = universe.sort_values("market_cap_m", ascending=False).head(config["universe_size"]).reset_index(drop=True)

    sectors, filings = fetch_sec_metadata(universe, config)
    universe = universe.merge(sectors[["ticker", "sector", "sic"]], on="ticker", how="left")
    sector_map = {row["ticker"]: row.get("sector") or "Unknown" for _, row in universe.iterrows()}

    _write_parquet(_downcast_numeric(universe), cache_path)
    return universe, sector_map, filings


def download_prices(universe_df: pd.DataFrame, start: str, end: str, cache_dir: Path, batch_size: int) -> pd.DataFrame:
    cache_path = cache_dir / "prices.parquet"
    cached = _read_cached(cache_path)
    if cached is not None:
        return cached

    import yfinance as yf

    frames: list[pd.DataFrame] = []
    ticker_to_mktcap = universe_df.set_index("ticker")["market_cap_m"].to_dict()
    tickers = universe_df["ticker"].tolist()

    for batch in track(list(_chunked(tickers, batch_size)), description="Downloading historical prices"):
        raw = yf.download(
            tickers=batch,
            start=start,
            end=end,
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=True,
        )
        panel = _coerce_history(raw, batch)
        if panel.empty:
            continue
        close_col = "adj_close" if "adj_close" in panel.columns else "close"
        if close_col in panel.columns and "volume" in panel.columns:
            panel["adtv_m"] = (
                (panel[close_col] * panel["volume"])
                .groupby(level="ticker")
                .rolling(window=20, min_periods=5)
                .mean()
                .droplevel(0)
                / 1_000_000
            )
        panel["market_cap_m"] = panel.index.get_level_values("ticker").map(ticker_to_mktcap)
        desired_columns = ["open", "high", "low", "close", "adj_close", "volume", "adtv_m", "market_cap_m"]
        for column in desired_columns:
            if column not in panel.columns:
                panel[column] = pd.NA
        frames.append(panel[desired_columns].copy())

    prices = pd.concat(frames).sort_index() if frames else pd.DataFrame()
    _write_parquet(_downcast_numeric(prices), cache_path)
    return prices


def download_earnings(universe_df: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    cache_path = cache_dir / "earnings.parquet"
    cached = _read_cached(cache_path)
    if cached is not None and not cached.empty:
        return cached

    import yfinance as yf

    records: list[dict[str, object]] = []
    for ticker in track(universe_df["ticker"].tolist(), description="Downloading earnings calendar"):
        try:
            earnings_dates = yf.Ticker(ticker).get_earnings_dates(limit=80)
        except Exception:
            continue
        if earnings_dates is None or earnings_dates.empty:
            continue

        frame = earnings_dates.reset_index()
        date_col = next((col for col in frame.columns if "date" in str(col).lower()), frame.columns[0])
        for _, row in frame.iterrows():
            earnings_date = pd.Timestamp(row[date_col]).normalize()
            records.append(
                {
                    "date": next_business_day(earnings_date),
                    "ticker": ticker,
                    "earnings_date": earnings_date,
                    "actual_eps": row.get("Reported EPS"),
                    "expected_eps": row.get("EPS Estimate"),
                }
            )

    earnings = pd.DataFrame.from_records(records)
    if earnings.empty:
        earnings = pd.DataFrame(
            columns=["earnings_date", "actual_eps", "expected_eps"],
            index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]),
        )
    else:
        earnings = earnings.drop_duplicates(subset=["date", "ticker"], keep="last").set_index(["date", "ticker"]).sort_index()

    _write_parquet(_downcast_numeric(earnings), cache_path)
    return earnings


def _extract_companyfacts_rows(companyfacts: dict, ticker: str) -> pd.DataFrame:
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    value_frames: list[pd.DataFrame] = []

    for output_column, tags in COMPANY_FACT_TAGS.items():
        rows: list[dict[str, object]] = []
        for tag in tags:
            fact = us_gaap.get(tag, {})
            for unit_name, entries in fact.get("units", {}).items():
                if not unit_name.upper().startswith("USD"):
                    continue
                for entry in entries:
                    if entry.get("form") not in {"10-K", "10-K/A"}:
                        continue
                    if entry.get("fp") not in {None, "FY"}:
                        continue
                    if not entry.get("end") or not entry.get("filed"):
                        continue
                    rows.append(
                        {
                            "report_date": pd.Timestamp(entry["end"]).normalize(),
                            "filing_date": pd.Timestamp(entry["filed"]).normalize(),
                            output_column: entry.get("val"),
                        }
                    )
        if not rows:
            continue
        frame = pd.DataFrame(rows).sort_values(["report_date", "filing_date"]).drop_duplicates(subset=["report_date"], keep="last")
        value_frames.append(frame)

    if not value_frames:
        return pd.DataFrame()

    merged = value_frames[0]
    for frame in value_frames[1:]:
        merged = merged.merge(frame, on=["report_date", "filing_date"], how="outer")

    merged["ticker"] = ticker
    merged["date"] = merged["filing_date"].map(next_business_day)
    return merged


def download_balance_sheet(universe_df: pd.DataFrame, cache_dir: Path, config: dict) -> pd.DataFrame:
    cache_path = cache_dir / "balance_sheet.parquet"
    cached = _read_cached(cache_path)
    if cached is not None:
        return cached

    session = _session(config["user_agent"])
    records: list[pd.DataFrame] = []
    iterator = universe_df[["ticker", "cik"]].drop_duplicates().iterrows()
    for _, row in track(iterator, total=len(universe_df), description="Downloading SEC companyfacts"):
        try:
            payload = _get_json(session, config["sec_companyfacts_url_template"].format(cik=int(row["cik"])))
        except Exception:
            continue
        frame = _extract_companyfacts_rows(payload, row["ticker"])
        if not frame.empty:
            records.append(frame)

    balance_sheet_df = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    if balance_sheet_df.empty:
        balance_sheet_df = pd.DataFrame(
            columns=[
                "report_date",
                "filing_date",
                "current_assets",
                "cash",
                "current_liabilities",
                "short_term_debt",
                "taxes_payable",
                "depreciation",
                "total_assets",
            ],
            index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]),
        )
    else:
        balance_sheet_df = (
            balance_sheet_df.sort_values(["ticker", "date", "report_date"])
            .drop_duplicates(subset=["date", "ticker"], keep="last")
            .set_index(["date", "ticker"])
            .sort_index()
        )

    _write_parquet(_downcast_numeric(balance_sheet_df), cache_path)
    return balance_sheet_df


def build_cache(config_path: str | Path | None = None) -> dict:
    config = load_config(config_path)
    universe_df, sector_map, filings = bootstrap_universe(config)
    prices = download_prices(
        universe_df=universe_df,
        start=config["data_start"],
        end=config["data_end"],
        cache_dir=config["cache_dir"],
        batch_size=config["price_batch_size"],
    )
    earnings = download_earnings(universe_df=universe_df, cache_dir=config["cache_dir"])
    balance_sheet = download_balance_sheet(universe_df=universe_df, cache_dir=config["cache_dir"], config=config)

    return {
        "cache_dir": str(config["cache_dir"]),
        "universe_shape": tuple(universe_df.shape),
        "prices_shape": tuple(prices.shape),
        "earnings_shape": tuple(earnings.shape),
        "balance_sheet_shape": tuple(balance_sheet.shape),
        "filings_shape": tuple(filings.shape),
        "sector_coverage": int(sum(sector != "Unknown" for sector in sector_map.values())),
    }


def main() -> None:
    console = Console()
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    console.print(build_cache(config_path))


if __name__ == "__main__":
    main()
