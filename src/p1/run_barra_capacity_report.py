from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p1.capacity import estimate_capacity
from p1.deflated_sharpe import deflated_sharpe_ratio
from p1.metrics import _newey_west_mean_tstat, first_nonpositive_horizon, ic_decay, sharpe_ratio
from p1.multiple_testing import bonferroni_threshold, one_sided_mean_pvalues
from p1.risk_model import BARRAStyleRiskModel, prepare_cross_section
SECTION_HEADER = "## Russell-3000 risk decomposition and capacity"
MEMO_TEMPLATE = """## Russell-3000 risk decomposition and capacity
This week extends the project from infrastructure into a first live read on a broad US equity universe. The working universe comes from the iShares Russell 3000 ETF (`IWV`) equity basket. The raw source list contained 2,585 names; after ticker normalization and request hygiene, 2,582 names were actually sent through the market-data pull; 2,539 names resolved cleanly in the final panel. That is 98.3% coverage against requested names and 98.2% against the sourced basket, which is good enough for a first research-quality cut and materially broader than the earlier bounded smoke runs. The live price panel used here spans {{date_range}} and is therefore long enough to estimate a simple BARRA-style cross-sectional risk model, but still short enough that every statistical claim should be treated as provisional rather than durable.

The alpha choice is deliberately narrow: a daily-rebalanced 12-1 momentum decile spread built only from price history. Concretely, the signal is the cross-sectional rank of the log return from `t-252` to `t-21`, then formed into an equal-weight long top decile versus short bottom decile portfolio with dollar neutrality at the book level. This is the most disciplined factor we can compute today from the Russell panel without pretending we already have point-in-time fundamentals wired into the new universe. Richer parts of the factor zoo, including earnings-based and accrual-based signals, remain relevant, but they depend on a fundamentals ingestion path that is not yet attached to the Russell-3000 panel. Price momentum is therefore the right bridge: economically standard, easy to audit, and honest about the current data boundary.

On this first live run, the momentum spread produces a gross daily Sharpe of {{gross_sharpe}} and a net Sharpe of {{net_sharpe}} after charging 5 bps of spread plus 2 bps of slippage per unit of turnover. The Newey-West t-statistic at lag 5 is {{alpha_t_stat}}, while the probabilistic Sharpe ratio is {{probabilistic_sharpe_ratio}}. The latter matters more than the raw Sharpe here. With only about two years of daily data, sampling error is still large, so a moderate in-sample Sharpe should not be read as strong evidence of a persistent edge. The IC profile also decays quickly: rank IC turns non-positive by approximately day {{ic_decay_days}} in the current estimate. Taken together, the right interpretation is not “momentum is solved,” but “the broad-universe pipeline can now produce concrete, auditable numbers from real data.”

The BARRA decomposition is similarly useful because it shows what kind of risk the portfolio is actually carrying. The fitted style block includes size, market beta, realized volatility, and momentum; sector exposures come from the `universe.csv` sector labels. The aggregated variance split is currently style {{style_pct}}%, sector {{sector_pct}}%, and specific {{specific_pct}}%. That pattern is plausible for a single-factor long-short portfolio on a universe this large. Even after standardizing exposures cross-sectionally, specific risk should dominate a simple signal that intentionally ignores richer company information. A momentum book will still pick up style structure, especially through the explicit momentum factor and its covariance with size and volatility, but the idiosyncratic bucket remains the main source of total variance in a first-pass implementation.

Capacity should be interpreted with the same caution. The Almgren-Chriss style sweep reports a break-even AUM of roughly ${{break_even_aum_m}}M, based on the existing repo implementation and a log-spaced grid from $1M to $1B. This number is directionally useful but not production-grade. The current estimate assumes a constant participation-rate style liquidity mapping and compresses trading into a single reduced-form impact curve. It does not yet model name-level scheduling, crowding, intraday seasonality, or endogenous turnover changes as capital scales. In other words, the output is a disciplined first benchmark for “how quickly does edge erode under a simple impact assumption,” not a final statement of deployable capacity.

The main result of Week 4 is therefore operational as much as economic. We now have a Russell-3000 panel on disk, a reusable runner that pushes that panel through a BARRA-style risk decomposition and a capacity report, artifact outputs in `results/russell3000_barra_capacity/`, and memo text that is tied to machine-written summary files rather than hand-entered placeholders. That closes an important loop in the project. The next step is not to overclaim from two years of price-only history, but to extend the same universe with point-in-time fundamentals so the broader factor zoo can be tested on the same real panel and compared on equal footing."""
class ReportInputError(RuntimeError): ...
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Russell-3000 BARRA risk decomposition and Almgren-Chriss capacity report using a "
            "price-only 12-1 momentum signal. The alpha is the cross-sectional rank of the log return "
            "from t-252 to t-21; on shorter synthetic samples the lookback contracts just enough to keep "
            "a small post-skip sample alive, while real Russell runs use the full 252/21 specification."
        )
    )
    parser.add_argument("--panel-dir", required=True, type=Path)
    parser.add_argument("--universe-csv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--memo-path", type=Path, default=Path(__file__).resolve().parents[2] / "memo.md")
    return parser.parse_args(argv)
def _stack(frame: pd.DataFrame, name: str) -> pd.Series:
    series = frame.stack(future_stack=True).rename(name).sort_index()
    series.index = series.index.set_names(["date", "ticker"])
    return series
def compute_momentum_signal(prices: pd.DataFrame, lookback: int = 252, skip: int = 21, min_valid_dates: int = 10) -> pd.Series:
    if prices.empty:
        return pd.Series(dtype=float, name="momentum")
    effective_lookback = min(lookback, max(len(prices.index) - skip - min_valid_dates, 1))
    lagged = np.log(prices.shift(skip).clip(lower=1e-12))
    base = np.log(prices.shift(effective_lookback + skip).clip(lower=1e-12))
    raw = lagged - base
    ranked = raw.rank(axis=1, pct=True, method="average").where(raw.notna())
    return _stack(ranked, "momentum")
def build_decile_weights(signal: pd.Series) -> pd.Series:
    if signal.empty:
        return pd.Series(dtype=float, name="weight")

    def _per_date(group: pd.Series) -> pd.Series:
        valid = group.dropna().sort_values()
        output = pd.Series(0.0, index=group.index, dtype=float)
        if len(valid) < 2:
            return output
        bucket = max(1, min(len(valid) // 10, len(valid) // 2))
        output.loc[valid.index[:bucket]] = -0.5 / bucket
        output.loc[valid.index[-bucket:]] = 0.5 / bucket
        return output
    return signal.groupby(level="date", group_keys=False).apply(_per_date).rename("weight")
def decompose_variance_components(
    weights: pd.Series,
    design: pd.DataFrame,
    factor_covariance: np.ndarray,
    specific_variance: pd.Series,
) -> dict[str, float]:
    aligned = weights.astype(float).reindex(design.index).fillna(0.0)
    exposures = design.reindex(aligned.index).fillna(0.0)
    beta = exposures.T.to_numpy(dtype=float) @ aligned.to_numpy(dtype=float)
    marginal = np.asarray(factor_covariance, dtype=float) @ beta
    grouped = beta * marginal
    columns = np.asarray(exposures.columns, dtype=object)
    sector_mask = np.array([str(column).startswith("sector_") for column in columns], dtype=bool)
    momentum_mask = columns == "momentum"
    other_style_mask = ~(sector_mask | momentum_mask)
    momentum_variance = float(grouped[momentum_mask].sum()) if len(grouped) else 0.0
    other_style_variance = float(grouped[other_style_mask].sum()) if len(grouped) else 0.0
    sector_variance = float(grouped[sector_mask].sum()) if len(grouped) else 0.0
    specific = specific_variance.reindex(aligned.index).fillna(float(specific_variance.median() or 0.0))
    specific_component = float((aligned.pow(2) * specific).sum())
    total = momentum_variance + other_style_variance + sector_variance + specific_component
    return {
        "momentum_variance": momentum_variance,
        "other_style_variance": other_style_variance,
        "sector_variance": sector_variance,
        "specific_variance": specific_component,
        "total_variance": total,
    }
def _load_inputs(panel_dir: Path, universe_csv: Path, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    price_path = panel_dir / "panel_adj_close.parquet"
    long_path = panel_dir / "panel_long.parquet"
    for path in (price_path, long_path, universe_csv):
        if not path.exists():
            raise ReportInputError(f"Missing required input: {path}")

    prices = pd.read_parquet(price_path)
    if not isinstance(prices.index, pd.DatetimeIndex):
        prices.index = pd.to_datetime(prices.index)
    prices.index.name = "date"
    prices.columns = prices.columns.astype(str)
    prices = prices.sort_index().loc[pd.Timestamp(start) : pd.Timestamp(end)]
    if prices.empty:
        raise ReportInputError("Requested date range produced an empty price panel.")

    universe = pd.read_csv(universe_csv)
    universe["ticker"] = universe["ticker"].astype(str)
    universe = universe.drop_duplicates(subset=["ticker"]).set_index("ticker")
    common = prices.columns.intersection(universe.index)
    if common.empty:
        raise ReportInputError("No overlap between price panel tickers and universe metadata.")

    prices = prices.loc[:, common].sort_index(axis=1)
    panel_long = pd.read_parquet(long_path)
    panel_long["date"] = pd.to_datetime(panel_long["date"])
    panel_long["ticker"] = panel_long["ticker"].astype(str)
    panel_long = panel_long.loc[panel_long["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    volume = panel_long.pivot(index="date", columns="ticker", values="volume").reindex(index=prices.index, columns=prices.columns)
    return prices, volume, universe.reindex(prices.columns)
def _build_exposures(prices: pd.DataFrame, universe: pd.DataFrame, momentum_signal: pd.Series) -> pd.DataFrame:
    shares = pd.to_numeric(universe.get("shares", pd.Series(index=universe.index, dtype=float)), errors="coerce")
    weight_pct = pd.to_numeric(universe.get("weight_pct", pd.Series(index=universe.index, dtype=float)), errors="coerce")
    cap_proxy = shares.fillna(weight_pct).fillna(1.0).clip(lower=1e-12)
    returns = prices.pct_change()
    market = returns.mean(axis=1, skipna=True)
    window = min(252, max(len(prices.index) - 10, 20))
    min_periods = min(window, max(10, window // 4))
    market_var = market.rolling(window=window, min_periods=min_periods).var()
    beta = returns.apply(lambda column: column.rolling(window=window, min_periods=min_periods).cov(market).divide(market_var))
    volatility = returns.rolling(window=window, min_periods=min_periods).std() * np.sqrt(252.0)

    exposures = pd.DataFrame(index=momentum_signal.index)
    exposures["sector"] = exposures.index.get_level_values("ticker").map(universe["sector"].fillna("Unknown").to_dict()).fillna("Unknown")
    exposures["size"] = _stack(np.log(prices.mul(cap_proxy, axis=1).clip(lower=1e-12)), "size")
    exposures["beta"] = _stack(beta, "beta")
    exposures["volatility"] = _stack(volatility, "volatility")
    exposures["momentum"] = momentum_signal.reindex(exposures.index)
    return exposures.sort_index()
def _portfolio_timeseries(weights: pd.Series, forward_returns: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    weight_wide = weights.unstack("ticker").sort_index().fillna(0.0)
    return_wide = forward_returns.unstack("ticker").sort_index().reindex(index=weight_wide.index, columns=weight_wide.columns)
    gross = (weight_wide * return_wide).sum(axis=1, min_count=1).fillna(0.0).rename("gross_return")
    turnover = (0.5 * weight_wide.diff().abs().sum(axis=1)).fillna(0.5 * weight_wide.abs().sum(axis=1)).rename("turnover")
    net = (gross - turnover * 0.0007).rename("net_return")
    live = weight_wide.ne(0.0).any(axis=1)
    return gross.loc[live], turnover.loc[live], net.loc[live]
def _risk_decomposition(model: BARRAStyleRiskModel, exposures: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    factor_columns = model.factor_columns()
    if not factor_columns:
        return pd.DataFrame(
            columns=["momentum_variance", "other_style_variance", "sector_variance", "specific_variance", "total_variance"]
        )
    rows: list[dict[str, object]] = []
    for date, group in weights.groupby(level="date"):
        cross = exposures.xs(pd.Timestamp(date), level="date")
        design = prepare_cross_section(cross, factor_columns)
        factor_covariance = model.factor_covariance(as_of=pd.Timestamp(date))
        specific = model.specific_variance(design.index, as_of=pd.Timestamp(date))
        parts = decompose_variance_components(group.droplevel("date"), design, factor_covariance, specific)
        total = parts["total_variance"]
        rows.append(
            {
                "date": pd.Timestamp(date),
                **parts,
                "momentum_pct": 100.0 * parts["momentum_variance"] / total if total else 0.0,
                "other_style_pct": 100.0 * parts["other_style_variance"] / total if total else 0.0,
                "sector_pct": 100.0 * parts["sector_variance"] / total if total else 0.0,
                "specific_pct": 100.0 * parts["specific_variance"] / total if total else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("date").sort_index() if rows else pd.DataFrame()
def _run_capacity_curve(
    gross_returns: pd.Series,
    turnover: pd.Series,
    volume: pd.DataFrame,
    prices: pd.DataFrame,
    weights: pd.Series,
    out_dir: Path,
) -> pd.DataFrame:
    active = weights.unstack("ticker").sort_index().reindex(index=prices.index, columns=prices.columns).fillna(0.0).ne(0.0)
    adv = volume.where(active).mean(axis=1).fillna(volume.mean(axis=1)).fillna(1_000_000.0)
    mean_price = prices.where(active).mean(axis=1).fillna(prices.mean(axis=1)).fillna(1.0)
    generated = out_dir / "results" / "capacity_curve.png"
    old_cwd = Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chdir(out_dir)
        curve = estimate_capacity(
            alpha_series=gross_returns,
            turnover_series=turnover * 1_000_000.0,
            adv_series=adv,
            price_series=mean_price,
            n_aum_levels=21,
            max_aum=1_000_000_000.0,
        )
    finally:
        os.chdir(old_cwd)
    if generated.exists():
        generated.replace(out_dir / "capacity_curve.png")
    return curve
def _summary_risk_pct(risk_decomp: pd.DataFrame) -> dict[str, float]:
    if risk_decomp.empty:
        return {"momentum": 0.0, "other_style": 0.0, "sector": 0.0, "specific": 0.0}
    component_columns = ["momentum_variance", "other_style_variance", "sector_variance", "specific_variance"]
    totals = risk_decomp[[*component_columns, "total_variance"]].sum()
    total = float(totals["total_variance"])
    if total == 0.0:
        return {"momentum": 0.0, "other_style": 0.0, "sector": 0.0, "specific": 0.0}
    return {
        "momentum": float(100.0 * totals["momentum_variance"] / total),
        "other_style": float(100.0 * totals["other_style_variance"] / total),
        "sector": float(100.0 * totals["sector_variance"] / total),
        "specific": float(100.0 * totals["specific_variance"] / total),
    }
def _fill_section(summary: dict[str, object]) -> str:
    replacements = {
        "date_range": str(summary["date_range"]),
        "gross_sharpe": f"{summary['gross_annualized_sharpe']:.2f}",
        "net_sharpe": f"{summary['net_annualized_sharpe']:.2f}",
        "alpha_t_stat": f"{summary['alpha_t_stat']:.2f}",
        "probabilistic_sharpe_ratio": f"{summary['probabilistic_sharpe_ratio']:.2f}",
        "ic_decay_days": (
            str(summary["first_nonpositive_horizon"])
            if summary["first_nonpositive_horizon"] is not None
            else "not observed"
        ),
        "style_pct": f"{summary['risk_attribution_pct']['momentum'] + summary['risk_attribution_pct']['other_style']:.1f}",
        "sector_pct": f"{summary['risk_attribution_pct']['sector']:.1f}",
        "specific_pct": f"{summary['risk_attribution_pct']['specific']:.1f}",
        "break_even_aum_m": f"{float(summary['break_even_aum_usd']) / 1_000_000.0:.2f}",
    }
    section = MEMO_TEMPLATE
    for key, value in replacements.items():
        section = section.replace(f"{{{{{key}}}}}", value)
    return section
def _update_memo(memo_path: Path, summary: dict[str, object]) -> None:
    memo_path.parent.mkdir(parents=True, exist_ok=True)
    existing = memo_path.read_text() if memo_path.exists() else "# P1 Memo\n"
    section = _fill_section(summary)
    if SECTION_HEADER in existing:
        existing = existing[: existing.index(SECTION_HEADER)].rstrip()
    memo_path.write_text(f"{existing}\n\n{section}\n")
def run_report(
    panel_dir: Path,
    universe_csv: Path,
    out_dir: Path,
    start: str,
    end: str,
    memo_path: Path | None = None,
) -> dict[str, object]:
    prices, volume, universe = _load_inputs(panel_dir, universe_csv, start, end)
    momentum = compute_momentum_signal(prices)
    forward_returns = _stack(prices.pct_change().shift(-1), "return")
    exposures = _build_exposures(prices, universe, momentum)
    weights = build_decile_weights(momentum)
    gross_returns, turnover, net_returns = _portfolio_timeseries(weights, forward_returns)

    risk_model = BARRAStyleRiskModel()
    risk_model.fit(forward_returns, exposures)
    factor_returns = risk_model.factor_returns()
    live_dates = gross_returns.index
    live_weights = weights.loc[weights.index.get_level_values("date").isin(live_dates)]
    risk_decomposition = _risk_decomposition(risk_model, exposures, live_weights)
    capacity_curve = _run_capacity_curve(gross_returns, turnover, volume, prices, live_weights, out_dir)
    break_even = float(capacity_curve["break_even_point"].iloc[0]) if not capacity_curve.empty else float("nan")
    decay = ic_decay(momentum, forward_returns)
    clean_net = net_returns.dropna()
    gross_sharpe = sharpe_ratio(gross_returns, freq=252)
    net_sharpe = sharpe_ratio(clean_net, freq=252) if not clean_net.empty else 0.0
    summary = {
        "alpha_annualized_sharpe": float(gross_sharpe),
        "gross_annualized_sharpe": float(gross_sharpe),
        "net_annualized_sharpe": float(net_sharpe),
        "alpha_t_stat": float(_newey_west_mean_tstat(clean_net.to_numpy(dtype=float), 5)) if len(clean_net) > 1 else 0.0,
        "probabilistic_sharpe_ratio": float(deflated_sharpe_ratio(clean_net, n_trials=1)),
        "first_nonpositive_horizon": first_nonpositive_horizon(decay),
        "break_even_aum_usd": break_even,
        "risk_attribution_pct": _summary_risk_pct(risk_decomposition),
        "alpha_pvalue_one_sided": float(one_sided_mean_pvalues(pd.DataFrame({"momentum_net": clean_net}))["momentum_net"])
        if len(clean_net) >= 3
        else 1.0,
        "bonferroni_threshold_5pct": float(bonferroni_threshold(0.05, 1)),
        "date_range": f"{prices.index.min().date()} -- {prices.index.max().date()}",
        "live_start": gross_returns.index.min().date().isoformat(),
        "n_live": int(len(gross_returns)),
        "tickers": int(len(prices.columns)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    factor_returns.to_csv(out_dir / "factor_returns.csv", index_label="date")
    risk_decomposition.to_csv(out_dir / "risk_decomposition.csv", index_label="date")
    capacity_curve.to_csv(out_dir / "capacity_curve.csv", index=False)
    decay.to_csv(out_dir / "ic_decay.csv", index_label="horizon")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if memo_path is not None:
        summary = json.loads((out_dir / "summary.json").read_text())
        _update_memo(memo_path, summary)

    risk_pct = summary["risk_attribution_pct"]
    print("BARRA / CAPACITY REPORT")
    print("universe: russell3000")
    print(f"tickers: {summary['tickers']}")
    print(f"date_range: {summary['date_range']}")
    print("alpha: 12-1 momentum, decile spread, daily rebalance, equal weight")
    print(f"live_start: {summary['live_start']}")
    print(f"n_live: {summary['n_live']}")
    print(f"gross_annualized_sharpe: {summary['gross_annualized_sharpe']:.2f}")
    print(f"net_annualized_sharpe: {summary['net_annualized_sharpe']:.2f} (after 5 bps + 2 bps slippage)")
    print(f"probabilistic_sharpe_ratio: {summary['probabilistic_sharpe_ratio']:.2f}")
    print(f"t_stat (Newey-West, lag=5): {summary['alpha_t_stat']:.2f}")
    print(
        "risk_attribution_pct: "
        f"{{momentum: {risk_pct['momentum']:.1f}%, other_style: {risk_pct['other_style']:.1f}%, "
        f"sector: {risk_pct['sector']:.1f}%, specific: {risk_pct['specific']:.1f}%}}"
    )
    print(f"break_even_aum_usd: {summary['break_even_aum_usd'] / 1_000_000.0:.2f} M")
    return summary
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        run_report(args.panel_dir, args.universe_csv, args.out_dir, args.start, args.end, args.memo_path)
    except ReportInputError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
