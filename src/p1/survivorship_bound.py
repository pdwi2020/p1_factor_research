from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from p1.artifacts import write_csv
from p1.french_data import load_french_factor
from p1.momentum_signals import capped_proportional_weights
from p1.panel import compute_liquidity_eligibility, load_panel


def build_umd_weights(
    prices: pd.DataFrame,
    size_proxy: pd.DataFrame,
    eligibility: pd.DataFrame,
    *,
    maximum_name_weight: float = 0.05,
) -> pd.DataFrame:
    """Build monthly 2x3 UMD weights from lagged momentum and a size proxy."""
    monthly_prices = prices.sort_index().resample(pd.offsets.MonthEnd()).last()
    monthly_eligibility = (
        eligibility.sort_index()
        .resample(pd.offsets.MonthEnd())
        .last()
        .reindex(index=monthly_prices.index, columns=monthly_prices.columns)
        .fillna(False)
        .astype(bool)
    )
    size = (
        size_proxy.sort_index()
        .resample(pd.offsets.MonthEnd())
        .last()
        .reindex(index=monthly_prices.index, columns=monthly_prices.columns)
    )
    momentum = monthly_prices.shift(1).div(monthly_prices.shift(12)).sub(1.0)
    weights = pd.DataFrame(np.nan, index=monthly_prices.index, columns=monthly_prices.columns)

    for date in monthly_prices.index:
        valid = (
            monthly_eligibility.loc[date]
            & size.loc[date].gt(0.0)
            & size.loc[date].notna()
            & momentum.loc[date].notna()
        )
        if valid.sum() < 4:
            continue

        current_size = size.loc[date, valid]
        current_momentum = momentum.loc[date, valid]
        size_median = current_size.median()
        lower_break = current_momentum.quantile(0.30)
        upper_break = current_momentum.quantile(0.70)
        small = current_size.le(size_median)
        big = current_size.gt(size_median)
        loser = current_momentum.le(lower_break)
        winner = current_momentum.ge(upper_break)
        legs = ((small & winner, 0.5), (big & winner, 0.5), (small & loser, -0.5), (big & loser, -0.5))
        if any(not mask.any() for mask, _ in legs):
            continue

        row = pd.Series(0.0, index=monthly_prices.columns)
        for mask, side_weight in legs:
            leg_size = current_size.loc[mask]
            allocation = capped_proportional_weights(
                leg_size,
                total_weight=abs(side_weight),
                maximum_fraction=maximum_name_weight,
            )
            row.loc[leg_size.index] = np.sign(side_weight) * allocation
        weights.loc[date] = row

    weights.index.name = "formation_date"
    return weights


def daily_umd_returns(prices: pd.DataFrame, formation_weights: pd.DataFrame) -> pd.Series:
    """Apply month-end weights during the following month and compute daily UMD."""
    aligned_prices = prices.sort_index().reindex(columns=formation_weights.columns)
    returns = aligned_prices.pct_change(fill_method=None)
    applied = formation_weights.copy()
    applied.index = applied.index.to_period("M") + 1
    applied = applied.reindex(returns.index.to_period("M"))
    applied.index = returns.index

    long_weights = applied.clip(lower=0.0).where(returns.notna())
    short_weights = -applied.clip(upper=0.0).where(returns.notna())
    long_total = long_weights.sum(axis=1, min_count=1)
    short_total = short_weights.sum(axis=1, min_count=1)
    long_return = (returns * long_weights).sum(axis=1, min_count=1).div(long_total.where(long_total.gt(0.0)))
    short_return = (returns * short_weights).sum(axis=1, min_count=1).div(short_total.where(short_total.gt(0.0)))
    factor = long_return.sub(short_return).dropna()
    factor.name = "replica_umd"
    return factor


def compound_monthly(returns: pd.Series) -> pd.Series:
    """Compound daily returns into calendar-month returns."""
    monthly = returns.dropna().resample(pd.offsets.MonthEnd()).apply(lambda values: (1.0 + values).prod() - 1.0)
    monthly.name = returns.name
    return monthly


def compare_return_series(
    replica: pd.Series,
    french: pd.Series,
    *,
    frequency: str,
) -> dict[str, object]:
    """Calculate overlap statistics for a replica and French momentum series."""
    if frequency not in {"daily", "monthly"}:
        raise ValueError("frequency must be 'daily' or 'monthly'")
    aligned = pd.concat(
        [replica.rename("replica"), french.rename("french")],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError(f"no overlapping {frequency} returns")

    annualization = 252 if frequency == "daily" else 12
    difference = aligned["replica"] - aligned["french"]
    return {
        "frequency": frequency,
        "overlap_start": aligned.index.min().date().isoformat(),
        "overlap_end": aligned.index.max().date().isoformat(),
        "n_observations": int(len(aligned)),
        "correlation": float(aligned["replica"].corr(aligned["french"])),
        "replica_annualized_mean": float(aligned["replica"].mean() * annualization),
        "french_annualized_mean": float(aligned["french"].mean() * annualization),
        "annualized_mean_gap": float(difference.mean() * annualization),
        "tracking_error": float(difference.std(ddof=1) * np.sqrt(annualization)),
    }


def compare_umd(
    replica_daily: pd.Series,
    french_daily: pd.Series,
    french_monthly: pd.Series,
) -> pd.DataFrame:
    """Compare UMD returns at daily and monthly frequencies."""
    replica_monthly = compound_monthly(replica_daily)
    valid_replica = replica_daily.dropna()
    valid_french = french_daily.dropna()
    replica_last_dates = valid_replica.index.to_series().groupby(valid_replica.index.to_period("M")).max()
    french_last_dates = valid_french.index.to_series().groupby(valid_french.index.to_period("M")).max()
    shared_months = replica_last_dates.index.intersection(french_last_dates.index)
    complete_months = shared_months[replica_last_dates.loc[shared_months].ge(french_last_dates.loc[shared_months])]
    replica_monthly = replica_monthly.loc[replica_monthly.index.to_period("M").isin(complete_months)]
    records = [
        compare_return_series(replica_daily, french_daily, frequency="daily"),
        compare_return_series(replica_monthly, french_monthly, frequency="monthly"),
    ]
    return pd.DataFrame.from_records(records)


def plot_cumulative_comparison(
    replica_daily: pd.Series,
    french_daily: pd.Series,
    output_path: Path,
) -> None:
    """Plot cumulative growth of the two daily series on their common dates."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    aligned = pd.concat(
        [replica_daily.rename("Current IWV replica"), french_daily.rename("French UMD")],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        raise ValueError("no overlapping daily returns for cumulative plot")
    cumulative = (1.0 + aligned).cumprod()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(10, 5.5))
    cumulative.plot(ax=axis, linewidth=1.5)
    axis.axhline(1.0, color="black", linewidth=0.8, alpha=0.5)
    axis.set_title("Cumulative UMD Return Comparison")
    axis.set_xlabel("")
    axis.set_ylabel("Growth of $1")
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def run_survivorship_bound(
    panel_dir: Path,
    french_dir: Path,
    out_dir: Path,
) -> pd.DataFrame:
    """Build the current-universe UMD replica and persist comparison outputs."""
    panel_path = Path(panel_dir)
    long_panel, prices = load_panel(panel_path)
    eligibility_long = compute_liquidity_eligibility(long_panel)
    eligibility = eligibility_long.pivot(index="date", columns="ticker", values="eligible")
    eligibility = eligibility.reindex(index=prices.index, columns=prices.columns).fillna(False)
    size_proxy = eligibility_long.pivot(
        index="date",
        columns="ticker",
        values="average_dollar_volume_20d",
    ).reindex(index=prices.index, columns=prices.columns)
    weights = build_umd_weights(prices, size_proxy, eligibility)
    replica_daily = daily_umd_returns(prices, weights)

    source_path = Path(french_dir)
    french_daily = load_french_factor(source_path / "momentum_daily.csv", "mom")
    french_monthly = load_french_factor(source_path / "momentum_monthly.csv", "mom")
    comparison = compare_umd(replica_daily, french_daily, french_monthly)

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(comparison, destination / "survivorship_bound.csv", index=False)
    plot_cumulative_comparison(
        replica_daily,
        french_daily,
        destination / "survivorship_bound.png",
    )
    return comparison


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare a current-universe UMD replica with French momentum.")
    parser.add_argument("--panel-dir", required=True, type=Path)
    parser.add_argument("--french-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    comparison = run_survivorship_bound(args.panel_dir, args.french_dir, args.out_dir)
    print(comparison.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "build_umd_weights",
    "compare_return_series",
    "compare_umd",
    "compound_monthly",
    "daily_umd_returns",
    "plot_cumulative_comparison",
    "run_survivorship_bound",
]
