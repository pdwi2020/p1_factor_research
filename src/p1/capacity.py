from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt


CAPACITY_COLUMNS = ["aum", "gross_alpha", "net_alpha", "break_even_point", "degradation_pct"]


def _as_series(data: pd.Series | pd.DataFrame, name: str) -> pd.Series:
    if isinstance(data, pd.DataFrame):
        if name in data.columns:
            series = data[name]
        elif data.shape[1] == 1:
            series = data.iloc[:, 0]
        else:
            raise ValueError(f"Expected a Series or single-column DataFrame for {name!r}.")
    else:
        series = data
    return pd.Series(series, dtype=float).rename(name)


def _break_even_aum(aum_grid: np.ndarray, net_alpha: np.ndarray) -> float:
    if len(aum_grid) == 0 or len(net_alpha) == 0:
        return float("nan")
    if np.all(net_alpha > 0.0):
        return float("nan")
    if net_alpha[0] <= 0.0:
        return float(aum_grid[0])

    crossing = np.flatnonzero(net_alpha <= 0.0)
    if len(crossing) == 0:
        return float("nan")

    idx = int(crossing[0])
    prev_idx = max(idx - 1, 0)
    x0 = float(aum_grid[prev_idx])
    x1 = float(aum_grid[idx])
    y0 = float(net_alpha[prev_idx])
    y1 = float(net_alpha[idx])
    if np.isclose(y0, y1):
        return x1
    weight = y0 / (y0 - y1)
    return float(x0 + weight * (x1 - x0))


def _write_capacity_figure(result: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    if not result.empty:
        ax.plot(result["aum"], result["gross_alpha"], label="Gross alpha", linewidth=2.0)
        ax.plot(result["aum"], result["net_alpha"], label="Net alpha", linewidth=2.0)
    ax.set_xscale("log")
    ax.set_xlabel("AUM")
    ax.set_ylabel("Alpha")
    ax.set_title("Capacity Curve")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def estimate_capacity(
    alpha_series: pd.Series | pd.DataFrame,
    turnover_series: pd.Series | pd.DataFrame,
    adv_series: pd.Series | pd.DataFrame,
    price_series: pd.Series | pd.DataFrame,
    impact_coef: float = 10.0,
    n_aum_levels: int = 20,
    max_aum: float = 1e10,
) -> pd.DataFrame:
    """Estimate alpha decay as deployable AUM rises."""

    if n_aum_levels <= 0:
        raise ValueError("n_aum_levels must be positive.")
    if max_aum <= 0.0:
        raise ValueError("max_aum must be positive.")

    alpha = _as_series(alpha_series, "alpha")
    turnover = _as_series(turnover_series, "turnover").abs()
    adv = _as_series(adv_series, "adv").abs()
    price = _as_series(price_series, "price").abs()

    aligned = pd.concat([alpha, turnover, adv, price], axis=1, join="inner").dropna()
    if aligned.empty:
        return pd.DataFrame(columns=CAPACITY_COLUMNS, dtype=float)

    dollar_adv = (aligned["adv"] * aligned["price"]).replace(0.0, np.nan)
    liquidity_load = np.sqrt((aligned["turnover"] / dollar_adv).clip(lower=0.0))
    liquidity_load = liquidity_load.replace([np.inf, -np.inf], np.nan).dropna()
    if liquidity_load.empty:
        return pd.DataFrame(columns=CAPACITY_COLUMNS, dtype=float)

    gross_alpha = float(aligned["alpha"].mean())
    capacity_ref = float(np.nanmedian(dollar_adv.dropna()))
    capacity_ref = max(capacity_ref, 1.0)
    impact_scale = float(impact_coef) / 10_000.0

    min_aum = min(1_000_000.0, max_aum)
    if np.isclose(min_aum, max_aum):
        aum_grid = np.asarray([float(max_aum)], dtype=float)
    else:
        aum_grid = np.geomspace(min_aum, float(max_aum), int(n_aum_levels))

    avg_liquidity_load = float(liquidity_load.mean())
    impact_curve = impact_scale * avg_liquidity_load * np.sqrt(aum_grid / capacity_ref)
    net_alpha = gross_alpha - impact_curve
    break_even_point = _break_even_aum(aum_grid, net_alpha)
    degradation_pct = np.where(
        np.isclose(gross_alpha, 0.0),
        0.0,
        ((gross_alpha - net_alpha) / abs(gross_alpha)) * 100.0,
    )

    result = pd.DataFrame(
        {
            "aum": aum_grid,
            "gross_alpha": gross_alpha,
            "net_alpha": net_alpha,
            "break_even_point": break_even_point,
            "degradation_pct": degradation_pct,
        }
    )
    _write_capacity_figure(result, Path("results") / "capacity_curve.png")
    return result


def compute_implementation_shortfall(
    trades: pd.DataFrame,
    prices: pd.Series | pd.DataFrame,
) -> float:
    """Compute signed implementation shortfall in currency terms."""

    if trades.empty:
        return 0.0

    required = {"date", "ticker", "shares", "execution_price"}
    missing = required.difference(trades.columns)
    if missing:
        raise KeyError(f"trades missing required columns: {sorted(missing)}")

    trades_frame = trades.copy()
    trades_frame["date"] = pd.to_datetime(trades_frame["date"])
    trades_frame["ticker"] = trades_frame["ticker"].astype(str)

    if "decision_price" in trades_frame.columns:
        benchmark = pd.Series(trades_frame["decision_price"], dtype=float)
    else:
        price_series = _as_series(prices, "price")
        if not isinstance(price_series.index, pd.MultiIndex):
            raise ValueError("prices must use a MultiIndex on ['date', 'ticker'] when decision_price is absent.")
        price_series.index = price_series.index.set_names(["date", "ticker"])
        benchmark_index = pd.MultiIndex.from_frame(trades_frame[["date", "ticker"]])
        benchmark_values = price_series.reindex(benchmark_index).to_numpy(dtype=float)
        benchmark = pd.Series(benchmark_values, index=trades_frame.index, name="decision_price")

    execution = pd.Series(trades_frame["execution_price"], dtype=float)
    signed_shares = pd.Series(trades_frame["shares"], dtype=float)
    if "side" in trades_frame.columns:
        side = trades_frame["side"].astype(str).str.lower()
        direction = side.map({"buy": 1.0, "sell": -1.0}).fillna(np.sign(signed_shares).replace(0.0, 1.0))
        signed_shares = signed_shares.abs() * direction

    benchmark = pd.Series(benchmark, dtype=float)
    valid = ~(benchmark.isna() | execution.isna() | signed_shares.isna())
    if not valid.any():
        return 0.0

    shortfall = ((execution[valid] - benchmark[valid]) * signed_shares[valid]).sum()
    return float(shortfall)
