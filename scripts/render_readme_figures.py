#!/usr/bin/env python3
"""Render README figures from published Russell-3000 research artifacts.

The published Russell run stores its machine-written summary, BARRA decomposition,
and capacity sweep under ``results/published``. If a full price
panel exists under ``results/``, the script will use it first. Otherwise it reads
the ignored local panel under ``$P1_DATA_DIR/panel_russell3000`` for the momentum,
IC, and regime figures.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("P1_RESULTS_DIR", ROOT / "results")).expanduser().resolve()
DATA_DIR = Path(os.environ.get("P1_DATA_DIR", ROOT / "data")).expanduser().resolve()
PUBLISHED_DIR = RESULTS_DIR / "published"
OUTPUT_DIR = PUBLISHED_DIR / "figures"
DATA_PANEL_DIR = DATA_DIR / "panel_russell3000"

DATE_START = "2024-04-19"
DATE_END = "2026-04-17"
LOOKBACK_DAYS = 252
SKIP_DAYS = 21
TRADING_DAYS = 252
TURNOVER_COST = 0.0007
BOOTSTRAP_DRAWS = 2_000
RNG_SEED = 42

COLORS = {
    "ink": "#0f172a",
    "grid": "#cbd5e1",
    "gross": "#2563eb",
    "net": "#ea580c",
    "momentum": "#1d4ed8",
    "other_style": "#7c3aed",
    "sector": "#0f766e",
    "specific": "#c2410c",
    "slate": "#64748b",
    "ash": "#e2e8f0",
    "green": "#047857",
    "red": "#b91c1c",
    "gold": "#ca8a04",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "axes.edgecolor": COLORS["grid"],
            "axes.facecolor": "white",
            "axes.labelcolor": COLORS["ink"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "font.family": "DejaVu Sans",
            "grid.alpha": 0.35,
            "grid.color": COLORS["grid"],
            "grid.linestyle": "--",
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.dpi": 180,
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
        }
    )


def stack_panel(frame: pd.DataFrame, name: str) -> pd.Series:
    series = frame.stack(future_stack=True).rename(name).sort_index()
    series.index = series.index.set_names(["date", "ticker"])
    return series


def annualized_sharpe(returns: pd.Series) -> float:
    clean = pd.Series(returns, dtype=float).dropna()
    std = clean.std(ddof=1)
    if clean.empty or std == 0.0 or np.isnan(std):
        return float("nan")
    return float(np.sqrt(TRADING_DAYS) * clean.mean() / std)


def bootstrap_mean_ci(values: pd.Series, rng: np.random.Generator) -> tuple[float, float]:
    clean = np.asarray(pd.Series(values, dtype=float).dropna(), dtype=float)
    if clean.size == 0:
        return float("nan"), float("nan")
    if clean.size == 1:
        only = float(clean[0])
        return only, only
    draws = rng.integers(0, clean.size, size=(BOOTSTRAP_DRAWS, clean.size))
    means = clean[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def normalize_price_panel(prices: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(prices.index, pd.DatetimeIndex):
        prices.index = pd.to_datetime(prices.index)
    prices.index.name = "date"
    prices.columns = prices.columns.astype(str)
    prices = prices.sort_index().loc[DATE_START:DATE_END]
    if prices.empty:
        raise ValueError("Price panel is empty after date filtering.")
    return prices


def load_wide_price_panel(path: Path) -> pd.DataFrame:
    return normalize_price_panel(pd.read_parquet(path))


def load_long_price_panel(path: Path) -> pd.DataFrame:
    panel_long = pd.read_parquet(path, columns=["date", "ticker", "adj_close"])
    wide = panel_long.pivot(index="date", columns="ticker", values="adj_close")
    return normalize_price_panel(wide)


def discover_price_panel() -> tuple[pd.DataFrame, str]:
    result_wide = sorted(RESULTS_DIR.rglob("panel_adj_close.parquet"))
    result_long = sorted(RESULTS_DIR.rglob("panel_long.parquet"))

    if result_wide:
        path = result_wide[0]
        prices = load_wide_price_panel(path)
        note = f"Loaded price panel from generated results artifact: {path.relative_to(ROOT)}"
        return prices, note

    if result_long:
        path = result_long[0]
        prices = load_long_price_panel(path)
        note = f"Loaded price panel from generated long-form results artifact: {path.relative_to(ROOT)}"
        return prices, note

    wide_fallback = DATA_PANEL_DIR / "panel_adj_close.parquet"
    long_fallback = DATA_PANEL_DIR / "panel_long.parquet"

    if wide_fallback.exists():
        prices = load_wide_price_panel(wide_fallback)
        note = (
            "No price panel was found under results/, so the script falls back to "
            f"{wide_fallback.relative_to(ROOT)} for the raw Russell-3000 history."
        )
        return prices, note

    if long_fallback.exists():
        prices = load_long_price_panel(long_fallback)
        note = (
            "No wide price panel is committed under results/, so the script rebuilds adj-close prices from "
            f"{long_fallback.relative_to(ROOT)}."
        )
        return prices, note

    raise FileNotFoundError("Could not find a local Russell-3000 price panel under results/ or the configured data directory.")


def load_capacity_curve() -> pd.DataFrame:
    path = PUBLISHED_DIR / "capacity_curve.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing published capacity curve: {path}")
    curve = pd.read_csv(path)
    required = {"aum", "gross_alpha", "net_alpha", "degradation_pct"}
    missing = required.difference(curve.columns)
    if missing:
        raise ValueError(f"capacity_curve.csv is missing columns: {sorted(missing)}")
    return curve.sort_values("aum").reset_index(drop=True)


def load_summary() -> dict[str, object]:
    path = PUBLISHED_DIR / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def load_risk_percentages(summary: dict[str, object]) -> dict[str, float]:
    published = summary.get("risk_attribution_pct")
    if isinstance(published, dict):
        momentum = float(published.get("momentum", published.get("style", 0.0)))
        other_style = float(published.get("other_style", 0.0))
        return {
            "momentum": momentum,
            "other_style": other_style,
            "sector": float(published.get("sector", 0.0)),
            "specific": float(published.get("specific", 0.0)),
        }

    path = PUBLISHED_DIR / "risk_decomposition.csv"
    if not path.exists():
        return {"momentum": 0.0, "other_style": 0.0, "sector": 0.0, "specific": 0.0}
    risk = pd.read_csv(path)
    if {"momentum_variance", "other_style_variance"}.issubset(risk.columns):
        component_columns = ["momentum_variance", "other_style_variance", "sector_variance", "specific_variance"]
    else:
        component_columns = ["style_variance", "sector_variance", "specific_variance"]
    totals = risk[[*component_columns, "total_variance"]].sum()
    total = float(totals["total_variance"])
    if total == 0.0:
        return {"momentum": 0.0, "other_style": 0.0, "sector": 0.0, "specific": 0.0}
    momentum_variance = float(totals.get("momentum_variance", totals.get("style_variance", 0.0)))
    return {
        "momentum": 100.0 * momentum_variance / total,
        "other_style": float(100.0 * totals.get("other_style_variance", 0.0) / total),
        "sector": float(100.0 * totals["sector_variance"] / total),
        "specific": float(100.0 * totals["specific_variance"] / total),
    }


def compute_momentum_signal(prices: pd.DataFrame) -> pd.Series:
    lagged = np.log(prices.shift(SKIP_DAYS).clip(lower=1e-12))
    base = np.log(prices.shift(LOOKBACK_DAYS + SKIP_DAYS).clip(lower=1e-12))
    raw = lagged - base
    ranked = raw.rank(axis=1, pct=True, method="average").where(raw.notna())
    return stack_panel(ranked, "momentum")


def build_decile_weights(signal: pd.Series) -> pd.Series:
    def per_date(group: pd.Series) -> pd.Series:
        valid = group.dropna().sort_values()
        output = pd.Series(0.0, index=group.index, dtype=float)
        if len(valid) < 2:
            return output
        bucket = max(1, min(len(valid) // 10, len(valid) // 2))
        output.loc[valid.index[:bucket]] = -0.5 / bucket
        output.loc[valid.index[-bucket:]] = 0.5 / bucket
        return output

    return signal.groupby(level="date", group_keys=False).apply(per_date).rename("weight")


def compute_strategy_returns(prices: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    signal = compute_momentum_signal(prices)
    weights = build_decile_weights(signal)
    forward_returns = stack_panel(prices.pct_change(fill_method=None).shift(-1), "forward_return")

    weight_wide = weights.unstack("ticker").sort_index().fillna(0.0)
    return_wide = forward_returns.unstack("ticker").sort_index().reindex(index=weight_wide.index, columns=weight_wide.columns)

    gross = (weight_wide * return_wide).sum(axis=1, min_count=1).fillna(0.0).rename("gross_return")
    turnover = (0.5 * weight_wide.diff().abs().sum(axis=1)).fillna(0.5 * weight_wide.abs().sum(axis=1)).rename("turnover")
    net = (gross - turnover * TURNOVER_COST).rename("net_return")
    return signal, gross, turnover, net


def compute_ic_decay(prices: pd.DataFrame, signal: pd.Series) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    horizons = [1, 5, 21, 63, 126, 252]
    rows: list[dict[str, object]] = []
    clean_signal = signal.dropna()

    for horizon in horizons:
        forward = prices.pct_change(periods=horizon, fill_method=None).shift(-horizon)
        forward_series = stack_panel(forward, "forward_return")
        aligned = pd.concat([clean_signal, forward_series], axis=1, join="inner").dropna()

        if aligned.empty:
            rows.append(
                {
                    "horizon": horizon,
                    "label": f"{horizon}d",
                    "ic": float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "n_dates": 0,
                    "available": False,
                }
            )
            continue

        def per_date(group: pd.DataFrame) -> float:
            if group["momentum"].nunique(dropna=True) <= 1 or group["forward_return"].nunique(dropna=True) <= 1:
                return float("nan")
            return float(group["momentum"].corr(group["forward_return"], method="spearman"))

        ic_by_date = aligned.groupby(level="date").apply(per_date).dropna()
        if ic_by_date.empty:
            rows.append(
                {
                    "horizon": horizon,
                    "label": f"{horizon}d",
                    "ic": float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "n_dates": 0,
                    "available": False,
                }
            )
            continue

        ci_low, ci_high = bootstrap_mean_ci(ic_by_date, rng)
        rows.append(
            {
                "horizon": horizon,
                "label": f"{horizon}d",
                "ic": float(ic_by_date.mean()),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n_dates": int(ic_by_date.size),
                "available": True,
            }
        )

    return pd.DataFrame(rows)


def compute_regime_stats(prices: pd.DataFrame, gross: pd.Series, net: pd.Series) -> tuple[pd.DataFrame, str]:
    if "SPY" in prices.columns:
        market_proxy = prices["SPY"].pct_change()
        source_note = "Regimes use SPY 21-day realized volatility, aggregated to month-end terciles."
    else:
        # SPY is not in the local Russell panel, so use the equal-weight universe return as a market proxy.
        market_proxy = prices.pct_change(fill_method=None).mean(axis=1, skipna=True)
        source_note = (
            "SPY is not present in the local panel, so regimes use the equal-weight Russell daily return "
            "proxy with month-end 21-day realized-vol terciles. The middle tercile is omitted from the chart."
        )

    realized_vol = market_proxy.rolling(21, min_periods=10).std() * np.sqrt(TRADING_DAYS)
    monthly_vol = realized_vol.groupby(pd.Grouper(freq="ME")).mean().dropna()
    terciles = monthly_vol.quantile([1.0 / 3.0, 2.0 / 3.0])
    low_cut = float(terciles.loc[1.0 / 3.0])
    high_cut = float(terciles.loc[2.0 / 3.0])

    regime_by_month = pd.Series("Mid vol", index=monthly_vol.index)
    regime_by_month.loc[monthly_vol <= low_cut] = "Low vol"
    regime_by_month.loc[monthly_vol >= high_cut] = "High vol"

    month_end_index = gross.index.to_period("M").to_timestamp("M")
    regime_daily = pd.Series(regime_by_month.reindex(month_end_index).to_numpy(), index=gross.index, name="regime")

    rows = []
    for regime in ["Low vol", "High vol"]:
        mask = regime_daily.eq(regime)
        rows.append(
            {
                "regime": regime,
                "gross_sharpe": annualized_sharpe(gross[mask]),
                "net_sharpe": annualized_sharpe(net[mask]),
                "n_days": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows), source_note


def plot_momentum_decile_spread(summary: dict[str, object], gross: pd.Series, net: pd.Series) -> None:
    cumulative_gross = (1.0 + gross.fillna(0.0)).cumprod()
    cumulative_net = (1.0 + net.fillna(0.0)).cumprod()
    active_dates = gross[gross.ne(0.0)].index
    first_active = active_dates.min() if not active_dates.empty else cumulative_gross.index.min()

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.axvspan(cumulative_gross.index.min(), first_active, color=COLORS["ash"], alpha=0.7)
    ax.plot(cumulative_gross.index, cumulative_gross, color=COLORS["gross"], linewidth=2.5, label="Gross")
    ax.plot(cumulative_net.index, cumulative_net, color=COLORS["net"], linewidth=2.4, label="Net after 5+2 bps")
    ax.axhline(1.0, color=COLORS["slate"], linewidth=1.0, alpha=0.7)
    ax.axvline(first_active, color=COLORS["slate"], linewidth=1.0, linestyle=":")
    ax.set_title("12-1 Momentum Decile Spread Cumulative Return")
    ax.set_ylabel("Growth of $1.00")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left")

    gross_sharpe = float(summary.get("gross_annualized_sharpe", annualized_sharpe(gross)))
    net_sharpe = float(summary.get("net_annualized_sharpe", annualized_sharpe(net)))
    summary_box = (
        f"Gross daily Sharpe: {gross_sharpe:.2f}\n"
        f"Net daily Sharpe: {net_sharpe:.2f}\n"
        f"First investable date: {first_active.date()}"
    )
    ax.text(
        0.015,
        0.98,
        summary_box,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"facecolor": "white", "edgecolor": COLORS["grid"], "boxstyle": "round,pad=0.45"},
    )
    ax.annotate(
        "Formation window\n252-day lookback + 21-day skip",
        xy=(first_active, 1.0),
        xytext=(0.39, 0.18),
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": COLORS["slate"], "linewidth": 1.0},
        fontsize=9,
        color=COLORS["ink"],
    )

    fig.text(
        0.01,
        -0.02,
        "Cumulative series spans the full panel window. The flat section before 2025-05-22 is the required signal-formation period.",
        fontsize=9,
        color=COLORS["slate"],
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "momentum_decile_spread.png")
    plt.close(fig)


def plot_ic_decay(ic_decay: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    x = np.arange(len(ic_decay))

    available = ic_decay["available"].to_numpy(dtype=bool)
    heights = ic_decay["ic"].fillna(0.0).to_numpy(dtype=float)
    ci_low = ic_decay["ci_low"].fillna(ic_decay["ic"]).to_numpy(dtype=float)
    ci_high = ic_decay["ci_high"].fillna(ic_decay["ic"]).to_numpy(dtype=float)
    lower = np.where(available, heights - ci_low, 0.0)
    upper = np.where(available, ci_high - heights, 0.0)

    colors = [COLORS["green"] if value >= 0.0 else COLORS["red"] for value in heights]
    bars = ax.bar(x, heights, color=colors, width=0.62, zorder=3)

    unavailable_idx = ic_decay.index[~ic_decay["available"]]
    for idx in unavailable_idx:
        bars[idx].set_facecolor(COLORS["ash"])
        bars[idx].set_edgecolor(COLORS["slate"])
        bars[idx].set_hatch("//")

    if available.any():
        avail_x = x[available]
        ax.errorbar(
            avail_x,
            heights[available],
            yerr=np.vstack([lower[available], upper[available]]),
            fmt="none",
            ecolor=COLORS["ink"],
            elinewidth=1.1,
            capsize=4,
            zorder=4,
        )

    for idx, row in ic_decay.iterrows():
        xpos = x[idx]
        if bool(row["available"]):
            value = float(row["ic"])
            offset = 0.004 if value >= 0.0 else -0.006
            va = "bottom" if value >= 0.0 else "top"
            ax.text(xpos, value + offset, f"{value:.3f}", ha="center", va=va, fontsize=9)
        else:
            ax.text(xpos, 0.006, "N/A", ha="center", va="bottom", fontsize=9, color=COLORS["slate"])

    ax.axhline(0.0, color=COLORS["slate"], linewidth=1.0)
    ax.set_xticks(x, ic_decay["label"].tolist())
    ax.set_ylabel("Mean Spearman IC")
    ax.set_title("IC Decay Across Forward Return Horizons")
    ax.set_ylim(min(-0.03, float(np.nanmin(heights)) - 0.015), max(0.03, float(np.nanmax(heights)) + 0.018))

    fig.text(
        0.01,
        -0.02,
        "Error bars show 95% bootstrap confidence intervals for the mean daily IC. The 252d horizon is unavailable on a 2-year panel once the 252/21 signal-formation window is applied.",
        fontsize=9,
        color=COLORS["slate"],
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ic_decay.png")
    plt.close(fig)


def plot_barra_variance_decomposition(risk_pct: dict[str, float]) -> None:
    labels = ["Momentum", "Other style", "Sector", "Specific"]
    values = [risk_pct["momentum"], risk_pct["other_style"], risk_pct["sector"], risk_pct["specific"]]
    palette = [COLORS["momentum"], COLORS["other_style"], COLORS["sector"], COLORS["specific"]]

    fig, ax = plt.subplots(figsize=(10, 2.9))
    left = 0.0
    for label, value, color in zip(labels, values, palette, strict=True):
        ax.barh(["Variance"], [value], left=left, color=color, height=0.55)
        x_text = left + value / 2.0
        text_color = "white" if value >= 8.0 else COLORS["ink"]
        font_size = 8.5 if value < 10.0 else 10.0
        ax.text(x_text, 0.0, f"{label}\n{value:.1f}%", ha="center", va="center", fontsize=font_size, color=text_color)
        left += value

    ax.set_xlim(0.0, 100.0)
    ax.set_xlabel("Share of total variance (%)")
    ax.set_title("BARRA Variance Decomposition")
    ax.grid(axis="x", alpha=0.35)

    fig.text(
        0.01,
        -0.08,
        "Published decomposition from results/published/summary.json. All percentages come directly from the published run.",
        fontsize=9,
        color=COLORS["slate"],
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "barra_variance_decomposition.png")
    plt.close(fig)


def plot_sharpe_by_regime(regime_stats: pd.DataFrame, regime_note: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    x = np.arange(len(regime_stats))
    width = 0.34

    gross_bars = ax.bar(x - width / 2.0, regime_stats["gross_sharpe"], width=width, color=COLORS["gross"], label="Gross")
    net_bars = ax.bar(x + width / 2.0, regime_stats["net_sharpe"], width=width, color=COLORS["net"], label="Net")
    ax.axhline(0.0, color=COLORS["slate"], linewidth=1.0)

    for bars, column in [(gross_bars, "gross_sharpe"), (net_bars, "net_sharpe")]:
        for bar, value in zip(bars, regime_stats[column], strict=True):
            offset = 0.05 if value >= 0.0 else -0.07
            va = "bottom" if value >= 0.0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2.0, value + offset, f"{value:.2f}", ha="center", va=va, fontsize=9)

    for xpos, n_days in zip(x, regime_stats["n_days"], strict=True):
        ax.text(xpos, ax.get_ylim()[0] + 0.08, f"n={n_days}", ha="center", va="bottom", fontsize=9, color=COLORS["slate"])

    ax.set_xticks(x, regime_stats["regime"].tolist())
    ax.set_ylabel("Annualized daily Sharpe")
    ax.set_title("Decile Spread Sharpe by Realized-Vol Regime")
    ax.legend(loc="upper right")

    fig.text(0.01, -0.03, regime_note, fontsize=9, color=COLORS["slate"])
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "sharpe_by_regime.png")
    plt.close(fig)


def plot_capacity_vs_decay(summary: dict[str, object], curve: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6))
    plot_frame = curve.copy()
    plot_frame["gross_bps"] = plot_frame["gross_alpha"] * 10_000.0
    plot_frame["net_bps"] = plot_frame["net_alpha"] * 10_000.0

    ax.fill_between(plot_frame["aum"], plot_frame["net_bps"], plot_frame["gross_bps"], color=COLORS["net"], alpha=0.12)
    ax.plot(plot_frame["aum"], plot_frame["gross_bps"], color=COLORS["gross"], linewidth=2.2, label="Gross alpha")
    ax.plot(plot_frame["aum"], plot_frame["net_bps"], color=COLORS["net"], linewidth=2.5, label="Net alpha")

    scatter = ax.scatter(
        plot_frame["aum"],
        plot_frame["net_bps"],
        c=plot_frame["degradation_pct"],
        cmap="viridis",
        s=60,
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
    )
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("Alpha degradation (%)")

    ax.axhline(0.0, color=COLORS["slate"], linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Capital deployed (USD, log scale)")
    ax.set_ylabel("Expected alpha (bps per day)")
    ax.set_title("Almgren-Chriss Capacity vs. Alpha Decay")
    ax.legend(loc="upper right")

    last_row = plot_frame.iloc[-1]
    break_even_value = summary.get("break_even_aum_usd")
    break_even = float(break_even_value) if break_even_value is not None else float("nan")
    if np.isfinite(break_even):
        annotation = f"Break-even: ${break_even / 1_000_000:.1f}M"
    else:
        annotation = (
            "Break-even not bracketed on the published $1M-$1B grid\n"
            f"Gap at $1B: {last_row['net_bps']:.2f} bps/day still positive"
        )
    ax.annotate(
        annotation,
        xy=(last_row["aum"], last_row["net_bps"]),
        xytext=(0.48, 0.16),
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": COLORS["slate"], "linewidth": 1.0},
        fontsize=9.5,
        color=COLORS["ink"],
        bbox={"facecolor": "white", "edgecolor": COLORS["grid"], "boxstyle": "round,pad=0.4"},
    )

    fig.text(
        0.01,
        -0.02,
        "Restaged from results/published/capacity_curve.csv. Color encodes percent alpha decay along the published AUM sweep.",
        fontsize=9,
        color=COLORS["slate"],
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "capacity_vs_decay.png")
    plt.close(fig)


def main() -> int:
    configure_matplotlib()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = load_summary()
    curve = load_capacity_curve()
    prices, panel_note = discover_price_panel()

    signal, gross, _turnover, net = compute_strategy_returns(prices)
    risk_pct = load_risk_percentages(summary)
    ic_decay = compute_ic_decay(prices, signal)
    regime_stats, regime_note = compute_regime_stats(prices, gross, net)

    summary.setdefault("break_even_aum_usd", float(curve["break_even_point"].iloc[0]) if "break_even_point" in curve else float("nan"))

    plot_momentum_decile_spread(summary, gross, net)
    plot_ic_decay(ic_decay)
    plot_barra_variance_decomposition(risk_pct)
    plot_sharpe_by_regime(regime_stats, regime_note)
    plot_capacity_vs_decay(summary, curve)

    print(panel_note)
    for path in sorted(path for path in OUTPUT_DIR.glob("*.png") if not path.name.startswith("._")):
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
