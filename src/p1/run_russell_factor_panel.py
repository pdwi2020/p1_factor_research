from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p1.panel import build_price_panel, load_panel, write_panel_diagnostics
from p1.universe_source import get_universe, normalize_tickers
from p1.yf_resilient import ResilientYFinance


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Russell-3000-sized price panel with resilient yfinance.")
    parser.add_argument("--source", choices=["iwv", "sp500"], default="iwv")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--max-tickers", type=int, default=None)
    parser.add_argument(
        "--strict-universe",
        action="store_true",
        help="Fail instead of falling back when the requested universe source is unavailable.",
    )
    parser.add_argument(
        "--universe-csv",
        type=Path,
        default=None,
        help="Reuse a saved universe file instead of fetching the current constituents.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Serve every ticker from cache-dir and never use the network.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Accepted for orchestration compatibility; cached downloads are always reused from cache-dir.",
    )
    return parser.parse_args()


def _configure_logging(out_dir: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.FileHandler(out_dir / "build.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def _normalize_universe_rows(universe: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for record in universe.to_dict(orient="records"):
        normalized = normalize_tickers([record.get("ticker", "")])
        if not normalized:
            continue
        ticker = normalized[0]
        if ticker in seen:
            continue
        seen.add(ticker)
        record["ticker"] = ticker
        rows.append(record)
    return pd.DataFrame(rows, columns=universe.columns)


def load_universe(source: str, strict: bool, universe_csv: Path | None) -> pd.DataFrame:
    """Read a saved universe when one is supplied; otherwise fetch the requested source."""
    if universe_csv is not None:
        raw = pd.read_csv(universe_csv, dtype=str, keep_default_na=False)
    else:
        raw = get_universe(source=source, fallback=not strict)
    return _normalize_universe_rows(raw)


def main() -> int:
    args = _parse_args()
    started = time.perf_counter()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _configure_logging(args.out_dir)
    logger = logging.getLogger(__name__)
    logger.info(
        "Starting panel build source=%s start=%s end=%s universe_csv=%s offline=%s",
        args.source,
        args.start,
        args.end,
        args.universe_csv,
        args.offline,
    )
    universe = load_universe(args.source, args.strict_universe, args.universe_csv)
    universe_path = args.out_dir / "universe.csv"
    if args.universe_csv is None or args.universe_csv.resolve() != universe_path.resolve():
        universe.to_csv(universe_path, index=False)

    tickers = universe["ticker"].tolist()
    if args.max_tickers is not None:
        tickers = tickers[: args.max_tickers]

    client = ResilientYFinance(
        cache_dir=args.cache_dir,
        per_host_rate_limit_sec=0.8,
        max_retries=10,
        offline=args.offline,
    )

    result = build_price_panel(
        tickers=tickers,
        start=args.start,
        end=args.end,
        resilient_client=client,
        parquet_out=args.out_dir,
    )
    long_panel, _ = load_panel(args.out_dir)
    write_panel_diagnostics(long_panel, args.out_dir, start=args.start, end=args.end)

    requested = result["stats"]["requested"]
    successful = result["stats"]["successful"]
    failed = result["stats"]["failed"]
    success_rate = (successful / requested) if requested else 0.0
    elapsed_sec = time.perf_counter() - started

    print("PANEL BUILD REPORT")
    print(f"universe_source: {args.universe_csv or args.source}")
    print(f"tickers_requested: {requested}")
    print(f"tickers_succeeded: {successful}")
    print(f"tickers_failed: {failed}")
    print(f"elapsed_sec: {elapsed_sec:.2f}")
    print(f"panel_rows: {len(long_panel)}")
    print(f"date_range: {args.start} -- {args.end}")
    logger.info(
        "Finished panel build requested=%d successful=%d failed=%d rows=%d elapsed_sec=%.2f",
        requested,
        successful,
        failed,
        len(long_panel),
        elapsed_sec,
    )

    if success_rate < 0.90:
        print("PANEL_DEGRADED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
