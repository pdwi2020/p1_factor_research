#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "p1_factor_zoo_mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p1.deflated_sharpe import deflated_sharpe_ratio  # noqa: E402
from p1.factors import compute_accruals, compute_quality, compute_sue  # noqa: E402
from p1.metrics import information_coefficient, newey_west_mean_tstat, sharpe_ratio  # noqa: E402
from p1.momentum_study import CONTEXT_FACTOR_ORDER, price_only_context_signals  # noqa: E402
from p1.multiple_testing import benjamini_hochberg, benjamini_yekutieli, bonferroni_threshold  # noqa: E402
from p1.run_barra_capacity_report import (  # noqa: E402
    build_decile_weights,
    compute_momentum_signal,
    portfolio_timeseries,
)


DATA_ROOT = Path(os.environ.get("P1_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()
RESULTS_ROOT = Path(os.environ.get("P1_RESULTS_DIR", REPO_ROOT / "results")).expanduser().resolve()
RESULTS_BASELINE_DIR = RESULTS_ROOT / "published"
DEFAULT_OUTPUT_DIR = RESULTS_ROOT / "factor_zoo_full"
FACTOR_ORDER = [
    "momentum_12_1",
    *CONTEXT_FACTOR_ORDER,
    "sue_pead",
    "sloan_accruals",
    "bab",
    "qmj",
]
IC_HORIZONS = [1, 5, 21, 63]
BASELINE_FALLBACK = {
    "gross_sharpe": 0.442910656216541,
    "alpha_t_stat": 0.43125237193031235,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Week 2 factor-zoo screen on the Russell-3000 panel.")
    parser.add_argument("--panel-dir", type=Path, default=None, help="Directory containing panel_adj_close.parquet and panel_long.parquet.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for summary files and plots.")
    return parser.parse_args(argv)


def configure_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    return logging.getLogger("factor_zoo")


def json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable.")


def _stack(frame: pd.DataFrame, name: str) -> pd.Series:
    series = frame.stack(future_stack=True).rename(name).sort_index()
    series.index = series.index.set_names(["date", "ticker"])
    return series


def _as_panel(frame: pd.DataFrame) -> pd.DataFrame:
    panel = frame.copy()
    if not isinstance(panel.index, pd.MultiIndex):
        if {"date", "ticker"}.issubset(panel.columns):
            panel = panel.set_index(["date", "ticker"])
        else:
            raise ValueError("Expected a MultiIndex or explicit date/ticker columns.")
    dates = pd.DatetimeIndex(pd.to_datetime(panel.index.get_level_values("date")))
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    tickers = panel.index.get_level_values("ticker").astype(str)
    panel.index = pd.MultiIndex.from_arrays([dates, tickers], names=["date", "ticker"])
    return panel.sort_index()


def _forward_fill_to_index(target_index: pd.MultiIndex, series: pd.Series, name: str) -> pd.Series:
    if len(target_index) == 0:
        return pd.Series(dtype=float, name=name)
    if series.dropna().empty:
        return pd.Series(np.nan, index=target_index, dtype=float, name=name)
    aligned = pd.DataFrame(index=target_index).join(series.rename(name), how="left")
    return aligned.groupby(level="ticker")[name].ffill().rename(name)


def discover_panel_dir(requested: Path | None, logger: logging.Logger) -> Path:
    if requested is not None:
        panel_dir = requested.resolve()
        required = [panel_dir / "panel_adj_close.parquet", panel_dir / "panel_long.parquet"]
        missing = [path for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing required panel files in {panel_dir}: {', '.join(str(path.name) for path in missing)}")
        return panel_dir

    search_roots = [
        RESULTS_BASELINE_DIR,
        RESULTS_ROOT,
        DATA_ROOT,
        REPO_ROOT,
    ]
    candidates: list[tuple[tuple[int, int, int], Path]] = []
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for price_path in root.rglob("panel_adj_close.parquet"):
            if price_path.name.startswith("._"):
                continue
            panel_dir = price_path.parent.resolve()
            if panel_dir in seen:
                continue
            long_path = panel_dir / "panel_long.parquet"
            if not long_path.exists():
                continue
            seen.add(panel_dir)
            try:
                shape = pd.read_parquet(price_path).shape
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping candidate panel dir %s because the parquet could not be read: %s", panel_dir, exc)
                continue
            score = (
                int("russell3000" in str(panel_dir).lower()),
                int(shape[1]),
                int(shape[0]),
            )
            candidates.append((score, panel_dir))

    if not candidates:
        raise FileNotFoundError("Could not auto-detect a panel directory with both panel_adj_close.parquet and panel_long.parquet.")

    candidates.sort(key=lambda item: item[0], reverse=True)
    logger.info("Panel auto-detect candidates: %s", ", ".join(str(path) for _, path in candidates))
    return candidates[0][1]


def load_panel(panel_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    prices = pd.read_parquet(panel_dir / "panel_adj_close.parquet")
    if not isinstance(prices.index, pd.DatetimeIndex):
        prices.index = pd.to_datetime(prices.index)
    prices.index = prices.index.tz_localize(None) if prices.index.tz is not None else prices.index
    prices.index.name = "date"
    prices.columns = prices.columns.astype(str)
    prices = prices.sort_index()

    long_panel = pd.read_parquet(panel_dir / "panel_long.parquet")
    long_panel["date"] = pd.to_datetime(long_panel["date"])
    long_panel["ticker"] = long_panel["ticker"].astype(str)
    long_panel = long_panel.sort_values(["date", "ticker"]).reset_index(drop=True)

    universe_path = panel_dir / "universe.csv"
    universe = None
    if universe_path.exists():
        universe = pd.read_csv(universe_path)
        universe["ticker"] = universe["ticker"].astype(str)
        universe = universe.drop_duplicates(subset=["ticker"]).sort_values("ticker").reset_index(drop=True)

    return prices, long_panel, universe


def discover_fundamental_bundle(logger: logging.Logger) -> dict[str, pd.DataFrame]:
    search_roots = [REPO_ROOT / "data", REPO_ROOT / "results"]
    candidate_dirs: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for name in ("earnings.parquet", "balance_sheet.parquet", "income_stmt.parquet"):
            for path in root.rglob(name):
                if path.name.startswith("._"):
                    continue
                candidate_dirs.add(path.parent.resolve())

    for directory in sorted(candidate_dirs):
        earnings_path = directory / "earnings.parquet"
        balance_path = directory / "balance_sheet.parquet"
        income_stmt_path = directory / "income_stmt.parquet"
        if not (earnings_path.exists() and balance_path.exists()):
            continue
        logger.info("Found fundamentals bundle in %s", directory)
        bundle = {
            "earnings": _as_panel(pd.read_parquet(earnings_path)),
            "balance_sheet": _as_panel(pd.read_parquet(balance_path)),
        }
        if income_stmt_path.exists():
            bundle["income_stmt"] = _as_panel(pd.read_parquet(income_stmt_path))
        return bundle

    logger.info("No real earnings/balance-sheet parquet bundle found. Fundamentals-based factors will be skipped.")
    return {}


def build_forward_returns(prices: pd.DataFrame, horizon: int) -> pd.Series:
    forward = prices.shift(-horizon).divide(prices) - 1.0
    return _stack(forward, "forward_return")


def build_bab_signal(prices: pd.DataFrame, logger: logging.Logger) -> tuple[pd.Series, str]:
    returns = prices.pct_change(fill_method=None)
    benchmark_path = REPO_ROOT / "data" / "cache" / "yfinance" / "SPY.parquet"
    benchmark_label = "equal-weight Russell-3000 market proxy"

    if benchmark_path.exists():
        benchmark = pd.read_parquet(benchmark_path)
        if "adj_close" not in benchmark.columns:
            raise KeyError(f"{benchmark_path} exists but does not contain an adj_close column.")
        benchmark.index = pd.to_datetime(benchmark.index)
        benchmark.index = benchmark.index.tz_localize(None) if benchmark.index.tz is not None else benchmark.index
        market_return = benchmark["adj_close"].astype(float).reindex(prices.index).pct_change()
        benchmark_label = "SPY"
    else:
        market_return = returns.mean(axis=1, skipna=True)

    window = min(252, max(len(prices.index) - 10, 20))
    min_periods = min(window, max(10, window // 4))
    market_variance = market_return.rolling(window=window, min_periods=min_periods).var()
    beta = returns.apply(
        lambda column: column.rolling(window=window, min_periods=min_periods).cov(market_return).divide(market_variance)
    )
    signal = _stack(-beta, "bab")
    logger.info("BAB beta source: %s", benchmark_label)
    return signal, f"rolling beta to {benchmark_label}"


def panel_signal(long_panel: pd.DataFrame, factor_name: str) -> tuple[pd.Series | None, str | None]:
    mapping = {
        "momentum_12_1": [("momentum_12_1", 1.0), ("momentum", 1.0)],
        "sue_pead": [("sue_pead", 1.0), ("sue", 1.0)],
        "sloan_accruals": [("sloan_accruals", -1.0), ("accruals", -1.0)],
        "bab": [("bab", 1.0), ("beta", -1.0)],
        "qmj": [("qmj", 1.0), ("quality", 1.0)],
    }
    panel = _as_panel(long_panel)
    for column, scale in mapping.get(factor_name, []):
        if column in panel.columns:
            signal = (panel[column].astype(float) * scale).rename(factor_name)
            return signal, f"panel column {column}"
    return None, None


def build_factor_signal(
    factor_name: str,
    prices: pd.DataFrame,
    long_panel: pd.DataFrame,
    daily_index: pd.MultiIndex,
    fundamentals: dict[str, pd.DataFrame],
    price_context: dict[str, pd.DataFrame],
    logger: logging.Logger,
) -> tuple[pd.Series | None, str | None]:
    signal, source = panel_signal(long_panel, factor_name)
    if signal is not None:
        return signal, source

    if factor_name == "momentum_12_1":
        return compute_momentum_signal(prices).rename(factor_name), "12-1 momentum from panel_adj_close"

    if factor_name == "bab":
        return build_bab_signal(prices, logger)

    if factor_name in CONTEXT_FACTOR_ORDER:
        return _stack(price_context[factor_name], factor_name), "price-only trailing signal"

    if factor_name == "sue_pead":
        earnings = fundamentals.get("earnings")
        if earnings is None:
            return None, "missing input column actual_eps / expected_eps (no earnings.parquet found)"
        raw_signal = compute_sue(earnings)
        if raw_signal.dropna().empty:
            return None, "earnings.parquet contains no usable SUE observations"
        signal = _forward_fill_to_index(daily_index, raw_signal, factor_name)
        return signal, "SUE forward-filled from earnings.parquet"

    if factor_name == "sloan_accruals":
        balance_sheet = fundamentals.get("balance_sheet")
        if balance_sheet is None:
            return None, "missing input columns current_assets/current_liabilities/total_assets (no balance_sheet.parquet found)"
        raw_signal = -compute_accruals(balance_sheet)
        if raw_signal.dropna().empty:
            return None, "balance_sheet.parquet contains no usable accrual observations"
        signal = _forward_fill_to_index(daily_index, raw_signal, factor_name)
        return signal, "negative accruals forward-filled from balance_sheet.parquet"

    if factor_name == "qmj":
        income_stmt = fundamentals.get("income_stmt")
        balance_sheet = fundamentals.get("balance_sheet")
        if income_stmt is None or balance_sheet is None:
            return None, "missing input columns gross_profit or operating_income plus total_assets (no income_stmt.parquet found)"
        raw_signal = compute_quality(income_stmt, balance_sheet)
        if raw_signal.dropna().empty:
            return None, "fundamental bundle contains no usable quality observations"
        signal = _forward_fill_to_index(daily_index, raw_signal, factor_name)
        return signal, "quality forward-filled from income_stmt.parquet and balance_sheet.parquet"

    raise KeyError(f"Unsupported factor: {factor_name}")


def compute_ic_decay(signal: pd.Series, prices: pd.DataFrame) -> dict[str, float]:
    decay: dict[str, float] = {}
    for horizon in IC_HORIZONS:
        horizon_returns = build_forward_returns(prices, horizon)
        decay[f"{horizon}d"] = float(information_coefficient(signal, horizon_returns)["rank_ic"])
    return decay


def summarize_factor(
    factor_name: str,
    signal: pd.Series,
    one_day_forward_returns: pd.Series,
    prices: pd.DataFrame,
) -> dict[str, object]:
    weights = build_decile_weights(signal)
    gross_returns, turnover, net_returns = portfolio_timeseries(weights, one_day_forward_returns)
    clean_net = net_returns.dropna()
    gross_sharpe = float(sharpe_ratio(gross_returns, freq=252))
    net_sharpe = float(sharpe_ratio(clean_net, freq=252)) if not clean_net.empty else 0.0
    t_stat = float(newey_west_mean_tstat(clean_net.to_numpy(dtype=float), 5)) if len(clean_net) >= 2 else 0.0
    p_value = float(norm.sf(t_stat))
    ic = float(information_coefficient(signal, one_day_forward_returns)["rank_ic"])
    dsr = float(deflated_sharpe_ratio(clean_net, n_trials=len(FACTOR_ORDER)))
    return {
        "status": "computed",
        "skip_reason": None,
        "source": "computed",
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "ic": ic,
        "ic_decay": compute_ic_decay(signal, prices),
        "t_stat": t_stat,
        "deflated_sharpe": dsr,
        "p_value": p_value,
        "n_returns": int(len(clean_net)),
        "gross_returns": gross_returns.rename(factor_name),
        "net_returns": clean_net.rename(factor_name),
        "turnover": turnover.rename(factor_name),
    }


def load_momentum_baseline() -> dict[str, float]:
    summary_path = RESULTS_BASELINE_DIR / "summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text())
        return {
            "gross_sharpe": float(
                payload.get("gross_annualized_sharpe", payload.get("gross_sharpe", BASELINE_FALLBACK["gross_sharpe"]))
            ),
            "alpha_t_stat": float(payload["alpha_t_stat"]),
        }
    return BASELINE_FALLBACK.copy()


def validate_momentum(result: dict[str, object], logger: logging.Logger) -> None:
    baseline = load_momentum_baseline()
    checks = [
        ("gross_sharpe", float(result["gross_sharpe"]), baseline["gross_sharpe"]),
        ("t_stat", float(result["t_stat"]), baseline["alpha_t_stat"]),
    ]
    issues = []
    for name, actual, expected in checks:
        denominator = max(abs(expected), 1e-12)
        relative_diff = abs(actual - expected) / denominator
        if relative_diff > 0.20:
            issues.append(
                f"{name}: actual={actual:.6f}, expected={expected:.6f}, relative_diff={relative_diff:.2%}"
            )
    if issues:
        diagnostic = "Momentum sanity check failed. " + " | ".join(issues)
        logger.error(diagnostic)
        raise RuntimeError(diagnostic)
    logger.info(
        "Momentum sanity check passed against baseline summary: gross_sharpe=%.4f, t_stat=%.4f",
        float(result["gross_sharpe"]),
        float(result["t_stat"]),
    )


def apply_multiple_testing(summary: dict[str, dict[str, object]]) -> tuple[pd.Series, pd.Series, pd.Series]:
    raw_p = pd.Series(
        {
            factor: (float(payload["p_value"]) if payload["status"] == "computed" else 1.0)
            for factor, payload in summary.items()
        },
        dtype=float,
    ).reindex(FACTOR_ORDER)
    bonf_threshold = bonferroni_threshold(0.05, len(FACTOR_ORDER))
    bonf = raw_p <= bonf_threshold
    bh_adjusted = benjamini_hochberg(raw_p)
    by_adjusted = benjamini_yekutieli(raw_p)
    bh = bh_adjusted <= 0.10
    by = by_adjusted <= 0.10
    for factor in FACTOR_ORDER:
        summary[factor]["p_value"] = float(raw_p[factor])
        summary[factor]["bonferroni_survives"] = bool(bonf[factor])
        summary[factor]["bh_survives"] = bool(bh[factor])
        summary[factor]["by_survives"] = bool(by[factor])
    return raw_p, bh_adjusted, by_adjusted


def build_summary_table(summary: dict[str, dict[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for factor in FACTOR_ORDER:
        payload = summary[factor]
        decay = payload.get("ic_decay", {}) or {}
        rows.append(
            {
                "factor": factor,
                "status": payload["status"],
                "skip_reason": payload.get("skip_reason"),
                "source": payload.get("source"),
                "gross_sharpe": payload.get("gross_sharpe"),
                "net_sharpe": payload.get("net_sharpe"),
                "ic": payload.get("ic"),
                "ic_decay_1d": decay.get("1d"),
                "ic_decay_5d": decay.get("5d"),
                "ic_decay_21d": decay.get("21d"),
                "ic_decay_63d": decay.get("63d"),
                "t_stat": payload.get("t_stat"),
                "deflated_sharpe": payload.get("deflated_sharpe"),
                "p_value": payload.get("p_value"),
                "bonferroni_survives": payload.get("bonferroni_survives"),
                "bh_survives": payload.get("bh_survives"),
                "by_survives": payload.get("by_survives"),
            }
        )
    return pd.DataFrame(rows)


def plot_pnl_curves(pnl: dict[str, pd.Series], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    for factor in FACTOR_ORDER:
        if factor not in pnl:
            continue
        curve = (1.0 + pnl[factor].fillna(0.0)).cumprod()
        ax.plot(curve.index, curve.values, linewidth=2.0, label=factor)
    ax.set_title("Net cumulative PnL by factor")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ic_decay(summary: dict[str, dict[str, object]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for factor in FACTOR_ORDER:
        payload = summary[factor]
        if payload["status"] != "computed":
            continue
        y = [payload["ic_decay"][f"{horizon}d"] for horizon in IC_HORIZONS]
        ax.plot(IC_HORIZONS, y, marker="o", linewidth=2.0, label=factor)
    ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
    ax.set_xticks(IC_HORIZONS)
    ax.set_xlabel("Horizon (days)")
    ax.set_ylabel("Rank IC")
    ax.set_title("IC decay by horizon")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_survivor_table(summary: dict[str, dict[str, object]], out_path: Path) -> None:
    matrix = np.array(
        [
            [
                1.0 if summary[factor]["bonferroni_survives"] else 0.0,
                1.0 if summary[factor]["bh_survives"] else 0.0,
                1.0 if summary[factor]["by_survives"] else 0.0,
            ]
            for factor in FACTOR_ORDER
        ],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(6, 0.75 * len(FACTOR_ORDER) + 2.0))
    ax.imshow(matrix, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks([0, 1, 2], labels=["Bonferroni", "BH FDR=0.10", "BY FDR=0.10"])
    ax.set_yticks(range(len(FACTOR_ORDER)), labels=FACTOR_ORDER)
    ax.set_title("Multiple-testing survivors")
    for row, factor in enumerate(FACTOR_ORDER):
        for col, key in enumerate(("bonferroni_survives", "bh_survives", "by_survives")):
            mark = "✓" if summary[factor][key] else "✗"
            ax.text(col, row, mark, ha="center", va="center", color="black", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def persist_outputs(
    out_dir: Path,
    summary: dict[str, dict[str, object]],
    pnl: dict[str, pd.Series],
) -> pd.DataFrame:
    json_ready: dict[str, dict[str, object]] = {}
    for factor in FACTOR_ORDER:
        payload = summary[factor].copy()
        payload.pop("gross_returns", None)
        payload.pop("net_returns", None)
        payload.pop("turnover", None)
        json_ready[factor] = payload

    summary_table = build_summary_table(json_ready)
    (out_dir / "summary.json").write_text(json.dumps(json_ready, indent=2, default=json_default))
    summary_table.to_csv(out_dir / "summary.csv", index=False)
    plot_pnl_curves(pnl, out_dir / "pnl_curves.png")
    plot_survivor_table(json_ready, out_dir / "survivor_table.png")
    plot_ic_decay(json_ready, out_dir / "ic_decay.png")
    return summary_table


def run(args: argparse.Namespace) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    logger = logging.getLogger("factor_zoo")
    panel_dir = discover_panel_dir(args.panel_dir, logger)
    logger.info("Using panel directory: %s", panel_dir)

    prices, long_panel, universe = load_panel(panel_dir)
    logger.info(
        "Loaded panel: %s dates, %s tickers, long rows=%s, universe rows=%s",
        len(prices.index),
        len(prices.columns),
        len(long_panel),
        0 if universe is None else len(universe),
    )

    fundamentals = discover_fundamental_bundle(logger)
    price_context = price_only_context_signals(prices)
    price_index = _stack(prices, "adj_close").index
    one_day_forward_returns = build_forward_returns(prices, 1)

    summary: dict[str, dict[str, object]] = {}
    pnl: dict[str, pd.Series] = {}
    computed_count = 0
    skipped_count = 0

    for factor in FACTOR_ORDER:
        signal, source = build_factor_signal(factor, prices, long_panel, price_index, fundamentals, price_context, logger)
        if signal is None:
            skipped_count += 1
            summary[factor] = {
                "status": "skipped",
                "skip_reason": source,
                "source": source,
                "gross_sharpe": None,
                "net_sharpe": None,
                "ic": None,
                "ic_decay": {f"{horizon}d": None for horizon in IC_HORIZONS},
                "t_stat": None,
                "deflated_sharpe": None,
                "p_value": 1.0,
                "bonferroni_survives": False,
                "bh_survives": False,
                "by_survives": False,
            }
            logger.warning("%s skipped: %s", factor, source)
            continue

        computed = summarize_factor(factor, signal, one_day_forward_returns, prices)
        computed["source"] = source
        summary[factor] = computed
        pnl[factor] = computed["net_returns"]
        computed_count += 1
        logger.info(
            "%s computed from %s | gross_sharpe=%.4f | net_sharpe=%.4f | t_stat=%.4f | p_value=%.4f",
            factor,
            source,
            float(computed["gross_sharpe"]),
            float(computed["net_sharpe"]),
            float(computed["t_stat"]),
            float(computed["p_value"]),
        )

        if factor == "momentum_12_1":
            validate_momentum(computed, logger)

    raw_p, bh_adjusted, by_adjusted = apply_multiple_testing(summary)
    logger.info("Conservative multiple-testing inputs (skipped factors assigned p=1.0): %s", raw_p.to_dict())
    logger.info("BH adjusted p-values: %s", bh_adjusted.to_dict())
    logger.info("BY adjusted p-values: %s", by_adjusted.to_dict())

    summary_table = persist_outputs(args.out_dir, summary, pnl)
    logger.info(
        "Finished factor zoo: tested=%s computed=%s skipped=%s bonferroni_survivors=%s bh_survivors=%s by_survivors=%s",
        len(FACTOR_ORDER),
        computed_count,
        skipped_count,
        int(summary_table["bonferroni_survives"].fillna(False).sum()),
        int(summary_table["bh_survives"].fillna(False).sum()),
        int(summary_table["by_survives"].fillna(False).sum()),
    )
    return summary, summary_table


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = configure_logging(args.out_dir)
    try:
        run(args)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Factor zoo run failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
