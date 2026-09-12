from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from p1.yf_resilient import ResilientYFinance


LOGGER = logging.getLogger(__name__)
LONG_PANEL_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
PRICE_COLUMNS = LONG_PANEL_COLUMNS[2:]
ELIGIBILITY_COLUMNS = [
    "date",
    "ticker",
    "price",
    "dollar_volume",
    "average_dollar_volume_20d",
    "eligible",
]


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


def trim_incomplete_final_dates(
    long_panel: pd.DataFrame,
    expected_names: int,
    *,
    minimum_coverage: float = 0.99,
) -> tuple[pd.DataFrame, list[str]]:
    """Remove trailing dates that do not meet the required name coverage."""
    if expected_names < 0:
        raise ValueError("expected_names must be non-negative")
    if not 0.0 < minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be in (0, 1]")
    if long_panel.empty or expected_names == 0:
        return long_panel.copy(), []

    frame = long_panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    dropped: list[str] = []
    while not frame.empty:
        final_date = frame["date"].max()
        names = frame.loc[frame["date"].eq(final_date), "ticker"].nunique()
        if names / expected_names >= minimum_coverage:
            break
        dropped.append(final_date.date().isoformat())
        frame = frame.loc[frame["date"].ne(final_date)].copy()
    return frame.reset_index(drop=True), dropped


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
    long_panel, dropped_final_dates = trim_incomplete_final_dates(
        long_panel,
        len(successful_tickers),
    )
    if dropped_final_dates:
        LOGGER.warning(
            "Excluded trailing panel dates below 99%% name coverage: %s",
            ", ".join(dropped_final_dates),
        )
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
        "dropped_final_dates": dropped_final_dates,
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


def panel_coverage_by_year(
    long_panel: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Count tickers with at least one valid adjusted close in each year."""
    frame = long_panel.loc[:, ["date", "ticker", "adj_close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    valid = frame.dropna(subset=["date", "ticker", "adj_close"])
    observed = valid.assign(year=valid["date"].dt.year).groupby("year")["ticker"].nunique()

    if start is not None and end is not None:
        years = pd.Index(range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1), name="year")
    elif observed.empty:
        years = pd.Index([], dtype="int64", name="year")
    else:
        years = pd.Index(range(int(observed.index.min()), int(observed.index.max()) + 1), name="year")

    return observed.reindex(years, fill_value=0).rename("names_with_data").reset_index()


def panel_first_dates(long_panel: pd.DataFrame) -> pd.DataFrame:
    """Return the first valid adjusted-close date observed for every ticker."""
    frame = long_panel.loc[:, ["date", "ticker", "adj_close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    valid = frame.dropna(subset=["date", "ticker", "adj_close"])
    first_dates = valid.groupby("ticker", sort=True)["date"].min().rename("first_date")
    return first_dates.reset_index()


def first_date_distribution(first_dates: pd.DataFrame) -> pd.DataFrame:
    """Summarize ticker first dates by calendar year."""
    if first_dates.empty:
        return pd.DataFrame(
            {
                "first_year": pd.Series(dtype="int64"),
                "names": pd.Series(dtype="int64"),
            }
        )
    years = pd.to_datetime(first_dates["first_date"]).dt.year
    return years.value_counts().sort_index().rename_axis("first_year").rename("names").reset_index()


def compute_liquidity_eligibility(
    long_panel: pd.DataFrame,
    min_price: float = 5.0,
    min_average_dollar_volume: float = 5_000_000.0,
    window: int = 20,
) -> pd.DataFrame:
    """Compute price and trailing-dollar-volume eligibility without future data."""
    if window < 1:
        raise ValueError("window must be positive")

    frame = long_panel.loc[:, ["date", "ticker", "adj_close", "volume"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["price"] = pd.to_numeric(frame["adj_close"], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    frame = frame.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    frame["dollar_volume"] = frame["price"] * frame["volume"]
    frame["average_dollar_volume_20d"] = frame.groupby("ticker", sort=False)[
        "dollar_volume"
    ].transform(lambda values: values.rolling(window=window, min_periods=window).mean())
    frame["eligible"] = (
        frame["price"].ge(min_price)
        & frame["average_dollar_volume_20d"].ge(min_average_dollar_volume)
    )
    return frame.loc[:, ELIGIBILITY_COLUMNS]


def daily_eligible_count(eligibility: pd.DataFrame) -> pd.DataFrame:
    """Count eligible names on each panel date."""
    frame = eligibility.loc[:, ["date", "eligible"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    counts = frame.groupby("date", sort=True)["eligible"].sum().astype("int64")
    return counts.rename("eligible_names").reset_index()


def write_panel_diagnostics(
    long_panel: pd.DataFrame,
    out_dir: Path,
    start: str,
    end: str,
) -> dict[str, object]:
    """Persist coverage and point-in-time liquidity diagnostics for a panel."""
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)

    coverage = panel_coverage_by_year(long_panel, start=start, end=end)
    first_dates = panel_first_dates(long_panel)
    first_distribution = first_date_distribution(first_dates)
    eligibility = compute_liquidity_eligibility(long_panel)
    eligible_count = daily_eligible_count(eligibility)

    coverage.to_csv(destination / "coverage_by_year.csv", index=False)
    first_dates.to_csv(destination / "first_dates.csv", index=False)
    first_distribution.to_csv(destination / "first_date_distribution.csv", index=False)
    eligible_count.to_csv(destination / "eligible_count.csv", index=False)

    valid_dates = pd.to_datetime(long_panel.get("date", pd.Series(dtype="datetime64[ns]"))).dropna()
    report: dict[str, object] = {
        "panel_rows": int(len(long_panel)),
        "names_with_data": int(first_dates["ticker"].nunique()),
        "first_panel_date": valid_dates.min().date().isoformat() if not valid_dates.empty else None,
        "last_panel_date": valid_dates.max().date().isoformat() if not valid_dates.empty else None,
        "coverage_by_year": coverage.to_dict(orient="records"),
        "first_date_distribution": first_distribution.to_dict(orient="records"),
        "liquidity": {
            "minimum_price": 5.0,
            "average_dollar_volume_window_days": 20,
            "minimum_average_dollar_volume": 5_000_000.0,
        },
    }
    (destination / "coverage_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


__all__ = [
    "build_price_panel",
    "compute_liquidity_eligibility",
    "daily_eligible_count",
    "first_date_distribution",
    "load_panel",
    "panel_coverage_by_year",
    "panel_first_dates",
    "trim_incomplete_final_dates",
    "write_panel_diagnostics",
]
