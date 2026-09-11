from __future__ import annotations

import argparse
import csv
import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests


FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
FRENCH_DATASETS = {
    "factors_daily": ("F-F_Research_Data_Factors_daily_CSV.zip", "daily"),
    "factors_monthly": ("F-F_Research_Data_Factors_CSV.zip", "monthly"),
    "momentum_daily": ("F-F_Momentum_Factor_daily_CSV.zip", "daily"),
    "momentum_monthly": ("F-F_Momentum_Factor_CSV.zip", "monthly"),
}


def _normalize_column(value: str) -> str:
    compact = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    aliases = {
        "mkt_rf": "mkt_rf",
        "mom": "mom",
        "smb": "smb",
        "hml": "hml",
        "rf": "rf",
    }
    return aliases.get(compact, compact)


def parse_french_csv(text: str, frequency: str) -> pd.DataFrame:
    """Parse one daily or monthly French factor table and discard its footer."""
    if frequency not in {"daily", "monthly"}:
        raise ValueError("frequency must be 'daily' or 'monthly'")

    rows = list(csv.reader(io.StringIO(text)))
    header_index: int | None = None
    columns: list[str] = []
    for index, row in enumerate(rows):
        if len(row) > 1 and not row[0].strip() and any(value.strip() for value in row[1:]):
            header_index = index
            columns = [_normalize_column(value) for value in row[1:]]
            break
    if header_index is None or not columns:
        raise ValueError("factor table header not found")

    date_pattern = re.compile(r"^\d{8}$" if frequency == "daily" else r"^\d{6}$")
    observations: list[list[object]] = []
    started = False
    for row in rows[header_index + 1 :]:
        date_value = row[0].strip() if row else ""
        if not date_pattern.fullmatch(date_value):
            if started:
                break
            continue
        if len(row) < len(columns) + 1:
            raise ValueError(f"factor row {date_value} has too few columns")
        started = True
        values = [pd.to_numeric(value.strip(), errors="coerce") / 100.0 for value in row[1 : len(columns) + 1]]
        observations.append([date_value, *values])

    if not observations:
        raise ValueError("factor table has no observations")

    frame = pd.DataFrame(observations, columns=["date", *columns])
    if frequency == "daily":
        frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d")
    else:
        frame["date"] = pd.PeriodIndex(frame["date"], freq="M").to_timestamp("M")
    return frame.set_index("date").sort_index()


def parse_french_zip(content: bytes, frequency: str) -> pd.DataFrame:
    """Extract and parse the sole factor CSV contained in a source archive."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv") and not name.startswith("__MACOSX/")
        ]
        if len(members) != 1:
            raise ValueError(f"expected one CSV in archive, found {len(members)}")
        text = archive.read(members[0]).decode("utf-8-sig", errors="replace")
    return parse_french_csv(text, frequency)


def download_french_data(
    out_dir: Path,
    *,
    refresh: bool = False,
    session: requests.Session | None = None,
    timeout: float = 60.0,
) -> dict[str, int]:
    """Cache the four source archives and write normalized factor CSV files."""
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    http = session or requests.Session()
    row_counts: dict[str, int] = {}

    for output_name, (archive_name, frequency) in FRENCH_DATASETS.items():
        archive_path = destination / archive_name
        if refresh or not archive_path.exists():
            response = http.get(f"{FRENCH_BASE_URL}/{archive_name}", timeout=timeout)
            response.raise_for_status()
            content = response.content
            parsed = parse_french_zip(content, frequency)
            archive_path.write_bytes(content)
        else:
            parsed = parse_french_zip(archive_path.read_bytes(), frequency)

        parsed.to_csv(destination / f"{output_name}.csv", index_label="date")
        row_counts[output_name] = int(len(parsed))

    return row_counts


def load_french_factor(path: Path, column: str) -> pd.Series:
    """Load one normalized French factor series from disk."""
    frame = pd.read_csv(path, parse_dates=["date"], index_col="date")
    if column not in frame.columns:
        raise ValueError(f"column {column!r} not found in {path}")
    series = pd.to_numeric(frame[column], errors="coerce").dropna().sort_index()
    series.name = column
    return series


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and normalize French factor data.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    row_counts = download_french_data(args.out_dir, refresh=args.refresh)
    for name, count in row_counts.items():
        print(f"{name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FRENCH_DATASETS",
    "download_french_data",
    "load_french_factor",
    "parse_french_csv",
    "parse_french_zip",
]
