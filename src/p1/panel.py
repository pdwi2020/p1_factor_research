from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from p1.yf_resilient import ResilientYFinance


LOGGER = logging.getLogger(__name__)
LONG_PANEL_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "raw_close", "volume"]
PRICE_COLUMNS = LONG_PANEL_COLUMNS[2:]
UNSCREENED_PANEL_FILENAME = "panel_long_unscreened.parquet"
ELIGIBILITY_COLUMNS = [
    "date",
    "ticker",
    "price",
    "dollar_volume",
    "average_dollar_volume_20d",
    "eligible",
]
BAD_PRINT_COLUMNS = [
    "date",
    "ticker",
    "flag_type",
    "action",
    "adjusted_return",
    "price_factor",
    "volume_ratio",
    "next_return",
]
PANEL_PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "raw_close"]
_SPLIT_RATIOS = (2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 50)
STANDARD_SPLIT_FACTORS = tuple(sorted([float(ratio) for ratio in _SPLIT_RATIOS] + [1.0 / ratio for ratio in _SPLIT_RATIOS]))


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
            "raw_close": pd.Series(dtype="float64"),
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


def _near_standard_split(price_factor: pd.Series, candidate: pd.Series, tolerance: float) -> pd.Series:
    """Flag candidate price factors within ``tolerance`` of a standard split ratio."""
    near = pd.Series(False, index=price_factor.index)
    values = price_factor.loc[candidate].to_numpy(dtype=float)
    if values.size:
        factors = np.asarray(STANDARD_SPLIT_FACTORS)
        distance = np.abs(np.log(values[:, None] / factors[None, :])).min(axis=1)
        near.loc[candidate] = distance <= np.log1p(tolerance)
    return near


def _split_listed_nearby(
    frame: pd.DataFrame,
    candidate: pd.Series,
    split_dates: Mapping[str, Iterable[object]] | None,
    window: int,
) -> pd.Series:
    """Flag candidate rows with a listed split within ``window`` observations of the same name."""
    listed = pd.Series(False, index=frame.index)
    if not split_dates:
        return listed
    dates = frame["date"].to_numpy(dtype="datetime64[ns]")
    rows_by_ticker = frame.groupby("ticker", sort=False).indices
    for row in frame.index[candidate]:
        events = split_dates.get(frame.at[row, "ticker"])
        if events is None:
            continue
        event_dates = pd.DatetimeIndex(pd.to_datetime(list(events))).normalize().to_numpy(dtype="datetime64[ns]")
        if event_dates.size == 0:
            continue
        ticker_dates = dates[rows_by_ticker[frame.at[row, "ticker"]]]
        row_position = np.searchsorted(ticker_dates, dates[row])
        event_positions = np.searchsorted(ticker_dates, event_dates)
        listed.at[row] = bool(np.any(np.abs(event_positions - row_position) <= window))
    return listed


def detect_bad_prints(
    long_panel: pd.DataFrame,
    *,
    split_dates: Mapping[str, Iterable[object]] | None = None,
    split_window_days: int = 5,
    ratio_tolerance: float = 0.03,
) -> pd.DataFrame:
    """Identify split-basis errors, spike reversals, and non-finite returns.

    A day whose price jump and volume change mirror each other is treated as a
    split-basis error only when a split is listed for that name within
    ``split_window_days`` observations or the price factor is a standard split
    ratio. Other such days are genuine large moves; they are kept and listed for
    review.
    """
    required = {"date", "ticker", "adj_close", "volume"}
    missing = required.difference(long_panel.columns)
    if missing:
        raise ValueError(f"panel missing bad-print inputs: {sorted(missing)}")
    if split_window_days < 0 or not 0.0 < ratio_tolerance < 1.0:
        raise ValueError("split_window_days must be non-negative and ratio_tolerance in (0, 1)")
    if long_panel.empty:
        return pd.DataFrame(columns=BAD_PRINT_COLUMNS)

    frame = long_panel.loc[:, ["date", "ticker", "adj_close", "volume"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["adj_close"] = pd.to_numeric(frame["adj_close"], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    frame = frame.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    grouped = frame.groupby("ticker", sort=False)
    previous_price = grouped["adj_close"].shift(1)
    previous_volume = grouped["volume"].shift(1)
    price_factor = frame["adj_close"].divide(previous_price)
    adjusted_return = price_factor.sub(1.0)
    volume_ratio = frame["volume"].divide(previous_volume)
    next_return = grouped["adj_close"].shift(-1).divide(frame["adj_close"]).sub(1.0)

    mirrored_jump = (
        (price_factor.lt(0.55) | price_factor.gt(1.9))
        & (volume_ratio.mul(price_factor).sub(1.0).abs().lt(0.35))
    )
    split_evidence = _near_standard_split(price_factor, mirrored_jump, ratio_tolerance) | _split_listed_nearby(
        frame,
        mirrored_jump,
        split_dates,
        split_window_days,
    )
    split_boundary = mirrored_jump & split_evidence
    spike_and_revert = adjusted_return.gt(0.50) & next_return.lt(-0.30)
    non_finite = adjusted_return.notna() & ~np.isfinite(adjusted_return)
    excluded = split_boundary | spike_and_revert | non_finite
    large_move_review = mirrored_jump & ~excluded
    large_return_review = adjusted_return.gt(1.0) & ~excluded & ~large_move_review

    records: list[pd.DataFrame] = []
    definitions = (
        (split_boundary, "split_boundary", "exclude"),
        (spike_and_revert, "spike_and_revert", "exclude"),
        (non_finite, "non_finite_return", "exclude"),
        (large_move_review, "large_move_review", "review"),
        (large_return_review, "large_positive_return_review", "review"),
    )
    metrics = frame.loc[:, ["date", "ticker"]].assign(
        adjusted_return=adjusted_return,
        price_factor=price_factor,
        volume_ratio=volume_ratio,
        next_return=next_return,
    )
    for mask, flag_type, action in definitions:
        flagged = metrics.loc[mask].copy()
        if flagged.empty:
            continue
        flagged.insert(2, "flag_type", flag_type)
        flagged.insert(3, "action", action)
        records.append(flagged)
    if not records:
        return pd.DataFrame(columns=BAD_PRINT_COLUMNS)
    return (
        pd.concat(records, ignore_index=True)
        .loc[:, BAD_PRINT_COLUMNS]
        .sort_values(["date", "ticker", "flag_type"], kind="stable")
        .reset_index(drop=True)
    )


def exclude_bad_print_prices(
    long_panel: pd.DataFrame,
    bad_prints: pd.DataFrame,
) -> pd.DataFrame:
    """Set price fields to missing for observations marked for exclusion."""
    if bad_prints.empty:
        return long_panel.copy()
    excluded = bad_prints.loc[bad_prints["action"].eq("exclude"), ["date", "ticker"]].drop_duplicates()
    if excluded.empty:
        return long_panel.copy()

    frame = long_panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    keys = pd.MultiIndex.from_frame(excluded.assign(date=pd.to_datetime(excluded["date"])))
    row_keys = pd.MultiIndex.from_frame(frame.loc[:, ["date", "ticker"]])
    mask = row_keys.isin(keys)
    price_columns = [column for column in PANEL_PRICE_COLUMNS if column in frame.columns]
    frame.loc[mask, price_columns] = np.nan
    return frame


def write_price_panels(
    long_panel: pd.DataFrame,
    parquet_dir: Path,
    *,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Persist the long panel and its wide adjusted-close view."""
    destination = Path(parquet_dir)
    destination.mkdir(parents=True, exist_ok=True)
    adj_close_wide = _empty_adj_close_panel()
    if not long_panel.empty:
        adj_close_wide = long_panel.pivot(index="date", columns="ticker", values="adj_close")
        adj_close_wide = adj_close_wide.reindex(columns=columns or list(pd.unique(long_panel["ticker"])))
        adj_close_wide.index.name = "date"
    long_panel.to_parquet(destination / "panel_long.parquet", index=False)
    adj_close_wide.to_parquet(destination / "panel_adj_close.parquet")
    return adj_close_wide


def build_price_panel(
    tickers: list[str],
    start: str,
    end: str,
    resilient_client: ResilientYFinance,
    parquet_out: Path,
) -> dict[str, dict]:
    """Download one ticker at a time and persist the unscreened panels.

    The unscreened long panel is the fixed input of ``p1.splits``, which adds
    traded closes, screens bad prints, and rewrites the study panels.
    """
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
    long_panel.to_parquet(parquet_dir / UNSCREENED_PANEL_FILENAME, index=False)
    write_price_panels(long_panel, parquet_dir, columns=successful_tickers)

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
    """Compute price and trailing-dollar-volume eligibility without future data.

    The price screen uses the traded close. Dollar volume multiplies the
    split-adjusted close by the split-adjusted volume, which equals traded
    dollar volume on every date.
    """
    if window < 1:
        raise ValueError("window must be positive")

    missing = {"raw_close", "close", "volume"}.difference(long_panel.columns)
    if missing:
        raise ValueError(f"panel missing eligibility inputs: {sorted(missing)}")
    frame = long_panel.loc[:, ["date", "ticker", "raw_close", "close", "volume"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["price"] = pd.to_numeric(frame["raw_close"], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    frame = frame.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    frame["dollar_volume"] = pd.to_numeric(frame["close"], errors="coerce") * frame["volume"]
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
    *,
    bad_prints: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Persist coverage, liquidity, and bad-print diagnostics for a panel.

    Without an explicit ``bad_prints`` table the screen runs without split
    histories, which is the state of a freshly built, unscreened panel.
    """
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)

    coverage = panel_coverage_by_year(long_panel, start=start, end=end)
    first_dates = panel_first_dates(long_panel)
    first_distribution = first_date_distribution(first_dates)
    eligibility = compute_liquidity_eligibility(long_panel)
    eligible_count = daily_eligible_count(eligibility)
    if bad_prints is None:
        bad_prints = detect_bad_prints(long_panel)

    bad_prints.to_csv(destination / "bad_prints.csv", index=False)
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
        "bad_prints": {
            "rows": int(len(bad_prints)),
            "counts_by_type": {
                str(key): int(value)
                for key, value in bad_prints["flag_type"].value_counts().sort_index().items()
            },
        },
    }
    (destination / "coverage_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


__all__ = [
    "STANDARD_SPLIT_FACTORS",
    "UNSCREENED_PANEL_FILENAME",
    "build_price_panel",
    "compute_liquidity_eligibility",
    "daily_eligible_count",
    "detect_bad_prints",
    "exclude_bad_print_prices",
    "first_date_distribution",
    "load_panel",
    "panel_coverage_by_year",
    "panel_first_dates",
    "trim_incomplete_final_dates",
    "write_panel_diagnostics",
    "write_price_panels",
]
