from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kurtosis, norm, skew

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "p1_momentum_study_mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p1.artifacts import write_csv, write_json
from p1.cv import PurgedWalkForwardCV
from p1.deflated_sharpe import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from p1.metrics import max_drawdown, newey_west_mean_tstat
from p1.momentum_signals import (
    TRADING_DAYS_PER_YEAR,
    align_monthly_signal,
    build_decile_portfolio,
    lagged_volatility_scale,
    monthly_residual_momentum_signal,
    portfolio_returns,
    raw_momentum_signal,
)
from p1.multiple_testing import benjamini_hochberg, benjamini_yekutieli
from p1.research_costs import (
    annualized_sharpe,
    apply_costs,
    bracketed_capacity_thresholds,
    capacity_curve,
    daily_cost_coefficients,
    rolling_market_inputs,
)


VARIANT_ORDER = [
    "raw_unscaled_monthly",
    "raw_unscaled_weekly",
    "raw_scaled_monthly",
    "raw_scaled_weekly",
    "residual_unscaled_monthly",
    "residual_unscaled_weekly",
    "residual_scaled_monthly",
    "residual_scaled_weekly",
]
CONTEXT_FACTOR_ORDER = [
    "one_month_reversal",
    "low_volatility",
    "high_52_week",
    "idiosyncratic_volatility",
]


@dataclass(frozen=True)
class VariantSpec:
    name: str
    signal: str
    scaled: bool
    frequency: str


VARIANT_SPECS = {
    name: VariantSpec(
        name=name,
        signal="residual" if name.startswith("residual") else "raw",
        scaled="_scaled_" in name,
        frequency="weekly" if name.endswith("weekly") else "monthly",
    )
    for name in VARIANT_ORDER
}


def load_study_config(path: Path) -> dict[str, object]:
    payload = yaml.safe_load(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError("study config must contain a mapping")
    for section in ("study", "signal", "portfolio", "costs", "selection", "capacity", "inference", "crashes"):
        if section not in payload:
            raise ValueError(f"study config missing section {section!r}")
    if int(payload["inference"]["trials"]) != len(VARIANT_ORDER):
        raise ValueError(f"inference.trials must equal the fixed trial count of {len(VARIANT_ORDER)}")
    return payload


def _load_french_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return frame.apply(pd.to_numeric, errors="coerce").sort_index()


def load_study_inputs(
    panel_dir: Path,
    french_dir: Path,
    config: dict[str, object],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load prices and derive all trailing-only market inputs."""
    price_path = panel_dir / "panel_adj_close.parquet"
    long_path = panel_dir / "panel_long.parquet"
    for path in (price_path, long_path, french_dir / "factors_monthly.csv", french_dir / "momentum_daily.csv"):
        if not path.exists():
            raise FileNotFoundError(f"missing required study input: {path}")

    prices = pd.read_parquet(price_path).sort_index()
    prices.index = pd.DatetimeIndex(pd.to_datetime(prices.index), name="date")
    prices.columns = prices.columns.astype(str)
    prices = prices.sort_index(axis=1)
    long_panel = pd.read_parquet(
        long_path,
        columns=["date", "ticker", "high", "low", "close", "adj_close", "raw_close", "volume"],
    )
    long_panel["date"] = pd.to_datetime(long_panel["date"])
    long_panel["ticker"] = long_panel["ticker"].astype(str)
    long_panel = long_panel.loc[long_panel["ticker"].isin(prices.columns)].copy()
    adjustment = long_panel["adj_close"].divide(long_panel["close"].replace(0.0, np.nan))
    long_panel["adjusted_high"] = long_panel["high"] * adjustment
    long_panel["adjusted_low"] = long_panel["low"] * adjustment

    def pivot(column: str) -> pd.DataFrame:
        wide = long_panel.pivot(index="date", columns="ticker", values=column)
        return wide.reindex(index=prices.index, columns=prices.columns)

    high = pivot("adjusted_high")
    low = pivot("adjusted_low")
    raw_close = pivot("raw_close")
    if not raw_close.notna().any().any():
        raise ValueError("panel raw_close is empty; run make splits before the study")
    split_adjusted_close = pivot("close")
    volume = pivot("volume")
    cost_config = config["costs"]
    half_spread, daily_volatility, adv = rolling_market_inputs(
        prices,
        high,
        low,
        volume,
        volume_prices=split_adjusted_close,
        spread_window=int(cost_config["spread_window"]),
        volatility_window=int(cost_config["volatility_window"]),
        adv_window=int(cost_config["average_dollar_volume_window"]),
    )
    portfolio_config = config["portfolio"]
    eligibility = raw_close.ge(float(portfolio_config["minimum_price"])) & adv.ge(
        float(portfolio_config["minimum_average_dollar_volume"])
    )
    eligibility &= half_spread.notna() & daily_volatility.notna()
    eligibility_changes = eligibility_changes_by_year(
        prices,
        raw_close,
        adv,
        minimum_price=float(portfolio_config["minimum_price"]),
        minimum_average_dollar_volume=float(portfolio_config["minimum_average_dollar_volume"]),
    )

    monthly_factors = _load_french_frame(french_dir / "factors_monthly.csv")
    daily_momentum = _load_french_frame(french_dir / "momentum_daily.csv")
    return (
        prices,
        raw_close,
        eligibility,
        eligibility_changes,
        half_spread,
        daily_volatility,
        adv,
        monthly_factors,
        daily_momentum,
    )


def eligibility_changes_by_year(
    adjusted_prices: pd.DataFrame,
    raw_prices: pd.DataFrame,
    adv: pd.DataFrame,
    *,
    minimum_price: float,
    minimum_average_dollar_volume: float,
) -> pd.DataFrame:
    """Count name-days changed by replacing adjusted-price thresholds."""
    liquid = adv.ge(minimum_average_dollar_volume)
    adjusted = adjusted_prices.ge(minimum_price) & liquid
    raw = raw_prices.ge(minimum_price) & liquid
    years = pd.Index(sorted(pd.DatetimeIndex(adjusted.index).year.unique()), name="year")
    rows: list[dict[str, int]] = []
    date_years = pd.DatetimeIndex(adjusted.index).year
    for year in years:
        selected = date_years == year
        adjusted_only = int((adjusted.loc[selected] & ~raw.loc[selected]).sum().sum())
        raw_only = int((raw.loc[selected] & ~adjusted.loc[selected]).sum().sum())
        rows.append(
            {
                "year": int(year),
                "adjusted_only_name_days": adjusted_only,
                "raw_only_name_days": raw_only,
                "total_changed_name_days": adjusted_only + raw_only,
            }
        )
    return pd.DataFrame(rows)


def build_study_signals(
    prices: pd.DataFrame,
    monthly_factors: pd.DataFrame,
    config: dict[str, object],
) -> dict[str, pd.DataFrame]:
    signal_config = config["signal"]
    raw = raw_momentum_signal(
        prices,
        lookback_days=int(signal_config["raw_lookback_days"]),
        skip_days=int(signal_config["raw_skip_days"]),
    )
    residual_monthly = monthly_residual_momentum_signal(
        prices,
        monthly_factors,
        regression_months=int(signal_config["residual_regression_months"]),
        minimum_months=int(signal_config["residual_minimum_months"]),
        residual_lookback_months=int(signal_config["residual_lookback_months"]),
        residual_skip_months=int(signal_config["residual_skip_months"]),
    )
    return {"raw": raw, "residual": align_monthly_signal(residual_monthly, prices.index)}


def _cost_kwargs(config: dict[str, object]) -> dict[str, float]:
    costs = config["costs"]
    return {
        "normal_borrow_rate": float(costs["normal_borrow_rate"]),
        "hard_borrow_rate": float(costs["hard_borrow_rate"]),
        "hard_adv_threshold": float(costs["hard_average_dollar_volume"]),
        "hard_price_threshold": float(costs["hard_price"]),
    }


def _variant_weights(
    base_weights: pd.DataFrame,
    stock_returns: pd.DataFrame,
    *,
    scaled: bool,
    portfolio_config: dict[str, object],
    implementation_lag_days: int = 0,
) -> pd.DataFrame:
    """Apply volatility scaling and an optional additional trading delay."""
    if implementation_lag_days < 0:
        raise ValueError("implementation lag must be non-negative")
    weights = base_weights
    if scaled:
        gross = portfolio_returns(weights, stock_returns).where(weights.abs().sum(axis=1).gt(0.0))
        scale = lagged_volatility_scale(
            gross,
            target_volatility=float(portfolio_config["target_volatility"]),
            window=int(portfolio_config["volatility_window"]),
            cap=float(portfolio_config["volatility_cap"]),
        )
        weights = weights.mul(scale.fillna(0.0), axis=0)
    if implementation_lag_days:
        weights = weights.shift(implementation_lag_days).fillna(0.0)
    return weights


def build_variant_coefficients(
    prices: pd.DataFrame,
    raw_close: pd.DataFrame,
    signals: dict[str, pd.DataFrame],
    eligibility: pd.DataFrame,
    half_spread: pd.DataFrame,
    daily_volatility: pd.DataFrame,
    adv: pd.DataFrame,
    config: dict[str, object],
) -> dict[str, pd.DataFrame]:
    stock_returns = prices.pct_change(fill_method=None)
    portfolio_config = config["portfolio"]
    output: dict[str, pd.DataFrame] = {}
    for signal_name in ("raw", "residual"):
        for frequency in ("monthly", "weekly"):
            base_weights = build_decile_portfolio(signals[signal_name], eligibility, frequency=frequency)
            for scaled in (False, True):
                name = f"{signal_name}_{'scaled' if scaled else 'unscaled'}_{frequency}"
                weights = _variant_weights(
                    base_weights,
                    stock_returns,
                    scaled=scaled,
                    portfolio_config=portfolio_config,
                )
                output[name] = daily_cost_coefficients(
                    weights,
                    stock_returns,
                    half_spread,
                    daily_volatility,
                    adv,
                    raw_close,
                    **_cost_kwargs(config),
                )
    return {name: output[name] for name in VARIANT_ORDER}


def _window_sample(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    sample = frame.loc[pd.Timestamp(start) : pd.Timestamp(end)]
    return sample.loc[sample["gross_exposure"].gt(0.0)]


def select_variant(
    coefficients: dict[str, pd.DataFrame],
    config: dict[str, object],
) -> tuple[str, pd.DataFrame, float]:
    study = config["study"]
    costs = config["costs"]
    reference_aum = float(study["reference_aum"])
    selection_returns: dict[str, pd.Series] = {}
    full_period_sharpes: dict[str, float] = {}
    for name in VARIANT_ORDER:
        evaluated = apply_costs(
            coefficients[name],
            aum=reference_aum,
            impact_coefficient=float(costs["impact_coefficient"]),
        )
        sample = _window_sample(evaluated, str(study["selection_start"]), str(study["selection_end"]))
        selection_returns[name] = sample["net_return"]
        clean = sample["net_return"].dropna()
        full_period_sharpes[name] = float(clean.mean() / clean.std(ddof=1)) if len(clean) >= 2 else float("nan")

    common_dates = pd.date_range(study["selection_start"], study["selection_end"], freq="B")
    split_frame = pd.DataFrame(index=common_dates)
    cv_config = config["selection"]
    cv = PurgedWalkForwardCV(
        n_splits=int(cv_config["folds"]),
        embargo_weeks=int(cv_config["embargo_weeks"]),
    )
    splits = list(cv.split(split_frame))
    rows: list[dict[str, object]] = []
    for name in VARIANT_ORDER:
        row: dict[str, object] = {
            "variant": name,
            "selection_daily_sharpe": full_period_sharpes[name],
        }
        fold_sharpes: list[float] = []
        for fold, (_, test_indices) in enumerate(splits, start=1):
            dates = common_dates[test_indices]
            sample = selection_returns[name].reindex(dates).dropna()
            score = annualized_sharpe(sample)
            fold_sharpes.append(score)
            row[f"fold_{fold}_net_sharpe"] = score
        row["mean_cv_net_sharpe"] = float(np.nanmean(fold_sharpes))
        rows.append(row)

    selection = pd.DataFrame(rows)
    valid_scores = selection["mean_cv_net_sharpe"].fillna(-np.inf)
    selected = str(selection.loc[valid_scores.idxmax(), "variant"])
    selection["selected"] = selection["variant"].eq(selected)
    sharpe_variance = float(np.nanvar(list(full_period_sharpes.values()), ddof=1))
    return selected, selection, sharpe_variance


def _sharpe_interval(returns: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    values = returns.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(values) < 4 or float(values.std(ddof=1)) == 0.0:
        return float("nan"), float("nan")
    daily_sharpe = float(values.mean() / values.std(ddof=1))
    adjustment = max(
        1.0
        - float(skew(values, bias=False)) * daily_sharpe
        + ((float(kurtosis(values, fisher=False, bias=False)) - 1.0) / 4.0) * daily_sharpe**2,
        1e-12,
    )
    standard_error = np.sqrt(adjustment / (len(values) - 1)) * np.sqrt(TRADING_DAYS_PER_YEAR)
    critical = float(norm.ppf(0.5 + confidence / 2.0))
    annualized = daily_sharpe * np.sqrt(TRADING_DAYS_PER_YEAR)
    return annualized - critical * standard_error, annualized + critical * standard_error


def _wealth_from_returns(returns: pd.Series) -> pd.Series:
    values = (1.0 + returns).cumprod().to_numpy(dtype=float)
    return pd.Series(np.concatenate(([1.0], values)))


def variant_statistics(
    sample: pd.DataFrame,
    *,
    sharpe_variance: float,
    n_trials: int = 8,
) -> dict[str, float | int | bool]:
    net = sample["net_return"].replace([np.inf, -np.inf], np.nan).dropna()
    gross = sample["gross_return"].reindex(net.index)
    if len(net) < 4:
        raise ValueError("variant statistics require at least four live observations")
    nw_lag = int(np.floor(4.0 * (len(net) / 100.0) ** (2.0 / 9.0)))
    nw_t = float(newey_west_mean_tstat(net.to_numpy(dtype=float), nw_lag))
    ci_lower, ci_upper = _sharpe_interval(net)
    return {
        "observations": int(len(net)),
        "gross_annualized_sharpe": annualized_sharpe(gross),
        "net_annualized_sharpe": annualized_sharpe(net),
        "net_sharpe_ci_lower": ci_lower,
        "net_sharpe_ci_upper": ci_upper,
        "newey_west_lag": nw_lag,
        "newey_west_t": nw_t,
        "net_max_drawdown": max_drawdown(_wealth_from_returns(net)),
        "average_daily_one_way_turnover": float(sample["turnover"].reindex(net.index).mean()),
        "net_hit_rate": float(net.gt(0.0).mean()),
        "probabilistic_sharpe_ratio": probabilistic_sharpe_ratio(net),
        "deflated_sharpe_ratio": deflated_sharpe_ratio(net, n_trials=n_trials, sharpe_variance=sharpe_variance),
        "dsr_n_trials": int(n_trials),
        "harvey_liu_zhu_t_gt_3": bool(nw_t > 3.0),
        "two_sided_p_value": float(2.0 * norm.sf(abs(nw_t))),
    }


def build_test_table(
    coefficients: dict[str, pd.DataFrame],
    selected: str,
    sharpe_variance: float,
    config: dict[str, object],
    *,
    spread_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    study = config["study"]
    costs = config["costs"]
    inference = config["inference"]
    evaluated_samples: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, object]] = []
    for name in VARIANT_ORDER:
        evaluated = apply_costs(
            coefficients[name],
            aum=float(study["reference_aum"]),
            spread_multiplier=spread_multiplier,
            impact_coefficient=float(costs["impact_coefficient"]),
        )
        evaluated = evaluated.loc[evaluated["gross_exposure"].gt(0.0)]
        sample = _window_sample(evaluated, str(study["test_start"]), str(study["test_end"]))
        evaluated_samples[name] = evaluated
        rows.append(
            {
                "variant": name,
                "selected": name == selected,
                **variant_statistics(
                    sample,
                    sharpe_variance=sharpe_variance,
                    n_trials=int(inference["trials"]),
                ),
            }
        )
    table = pd.DataFrame(rows)
    pvalues = table.set_index("variant")["two_sided_p_value"]
    table["bh_adjusted_p"] = table["variant"].map(benjamini_hochberg(pvalues))
    table["by_adjusted_p"] = table["variant"].map(benjamini_yekutieli(pvalues))
    discovery_rate = float(inference["discovery_rate"])
    table["bh_survives"] = table["bh_adjusted_p"].le(discovery_rate)
    table["by_survives"] = table["by_adjusted_p"].le(discovery_rate)
    return table, evaluated_samples


def build_cost_sensitivity(
    coefficients: pd.DataFrame,
    config: dict[str, object],
) -> pd.DataFrame:
    study = config["study"]
    costs = config["costs"]
    rows: list[dict[str, float]] = []
    for spread in costs["sensitivity_spread"]:
        for impact in costs["sensitivity_impact"]:
            for borrow in costs["sensitivity_borrow"]:
                evaluated = apply_costs(
                    coefficients,
                    aum=float(study["reference_aum"]),
                    spread_multiplier=float(spread),
                    impact_coefficient=float(impact),
                    borrow_multiplier=float(borrow),
                )
                sample = _window_sample(evaluated, str(study["test_start"]), str(study["test_end"]))
                rows.append(
                    {
                        "spread_multiplier": float(spread),
                        "impact_coefficient": float(impact),
                        "borrow_multiplier": float(borrow),
                        "net_annualized_sharpe": annualized_sharpe(sample["net_return"]),
                        "annualized_net_return": float(sample["net_return"].mean() * TRADING_DAYS_PER_YEAR),
                        "annualized_spread_cost": float(sample["spread_cost"].mean() * TRADING_DAYS_PER_YEAR),
                        "annualized_impact_cost": float(sample["impact_cost"].mean() * TRADING_DAYS_PER_YEAR),
                        "annualized_borrow_cost": float(sample["borrow_cost"].mean() * TRADING_DAYS_PER_YEAR),
                    }
                )
    return pd.DataFrame(rows)


def build_capacity_table(coefficients: pd.DataFrame, config: dict[str, object]) -> pd.DataFrame:
    study = config["study"]
    costs = config["costs"]
    capacity = config["capacity"]
    sample = _window_sample(coefficients, str(study["test_start"]), str(study["test_end"]))
    grid = np.geomspace(
        float(capacity["minimum_aum"]),
        float(capacity["maximum_aum"]),
        int(capacity["grid_points"]),
    )
    curve = capacity_curve(sample, grid, impact_coefficient=float(costs["impact_coefficient"]))
    thresholds = bracketed_capacity_thresholds(
        sample,
        grid,
        reference_aum=float(capacity["reference_aum"]),
        impact_coefficient=float(costs["impact_coefficient"]),
    )
    curve["annualized_net_alpha"] = curve["annualized_net_return"]
    curve["annualized_trading_cost"] = curve["annualized_spread_cost"] + curve["annualized_impact_cost"]
    return curve.merge(thresholds, on="leg", how="left")


def build_crash_table(
    evaluated_samples: dict[str, pd.DataFrame],
    french_momentum: pd.DataFrame,
    config: dict[str, object],
) -> pd.DataFrame:
    variants = ["raw_unscaled_monthly", "raw_scaled_monthly", "residual_unscaled_monthly"]
    study = config["study"]
    momentum_column = "mom" if "mom" in french_momentum.columns else french_momentum.columns[0]
    wml = french_momentum[momentum_column].loc[pd.Timestamp(study["test_start"]) : pd.Timestamp(study["test_end"])]
    shared_dates = evaluated_samples["raw_unscaled_monthly"].index.intersection(wml.index)
    worst_dates = wml.reindex(shared_dates).dropna().nsmallest(10).index
    events: list[tuple[str, str, pd.Timestamp, pd.Timestamp, float]] = [
        (str(row["name"]), "window", pd.Timestamp(row["start"]), pd.Timestamp(row["end"]), float("nan"))
        for row in config["crashes"]
    ]
    events.extend(
        (
            f"wml_worst_{rank:02d}",
            "worst_wml_day",
            pd.Timestamp(date),
            pd.Timestamp(date),
            float(wml.loc[date]),
        )
        for rank, date in enumerate(worst_dates, start=1)
    )
    rows: list[dict[str, object]] = []
    for event, event_type, start, end, wml_return in events:
        for variant in variants:
            returns = evaluated_samples[variant]["net_return"].loc[start:end].dropna()
            wealth = _wealth_from_returns(returns)
            rows.append(
                {
                    "event": event,
                    "event_type": event_type,
                    "variant": variant,
                    "start": start.date().isoformat(),
                    "end": end.date().isoformat(),
                    "observations": int(len(returns)),
                    "wml_return": wml_return,
                    "cumulative_net_return": float(wealth.iloc[-1] - 1.0) if len(returns) else float("nan"),
                    "net_max_drawdown": max_drawdown(wealth) if len(returns) else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def price_only_context_signals(prices: pd.DataFrame, window: int = 126) -> dict[str, pd.DataFrame]:
    """Create the four price-only signals used by the separate context zoo."""
    returns = prices.pct_change(fill_method=None)
    market = returns.mean(axis=1, skipna=True)
    market_variance = market.rolling(window, min_periods=window).var()
    beta = returns.rolling(window, min_periods=window).cov(market).divide(market_variance, axis=0)
    residual = returns - beta.shift(1).mul(market, axis=0)
    return {
        "one_month_reversal": -np.log(prices / prices.shift(21)),
        "low_volatility": -returns.rolling(window, min_periods=window).std(ddof=1),
        "high_52_week": prices.divide(prices.rolling(252, min_periods=252).max()),
        "idiosyncratic_volatility": -residual.rolling(window, min_periods=window).std(ddof=1),
    }


def build_context_zoo(
    prices: pd.DataFrame,
    raw_close: pd.DataFrame,
    eligibility: pd.DataFrame,
    half_spread: pd.DataFrame,
    daily_volatility: pd.DataFrame,
    adv: pd.DataFrame,
    config: dict[str, object],
) -> pd.DataFrame:
    study = config["study"]
    costs = config["costs"]
    stock_returns = prices.pct_change(fill_method=None)
    rows: list[dict[str, object]] = []
    for name, signal in price_only_context_signals(prices).items():
        weights = build_decile_portfolio(signal, eligibility, frequency="monthly")
        coefficients = daily_cost_coefficients(
            weights,
            stock_returns,
            half_spread,
            daily_volatility,
            adv,
            raw_close,
            **_cost_kwargs(config),
        )
        evaluated = apply_costs(
            coefficients,
            aum=float(study["reference_aum"]),
            impact_coefficient=float(costs["impact_coefficient"]),
        )
        sample = _window_sample(evaluated, str(study["test_start"]), str(study["test_end"]))
        net = sample["net_return"].dropna()
        lag = int(np.floor(4.0 * (len(net) / 100.0) ** (2.0 / 9.0)))
        t_stat = newey_west_mean_tstat(net.to_numpy(dtype=float), lag)
        rows.append(
            {
                "factor": name,
                "observations": int(len(net)),
                "net_annualized_sharpe": annualized_sharpe(net),
                "newey_west_lag": lag,
                "newey_west_t": t_stat,
                "two_sided_p_value": float(2.0 * norm.sf(abs(t_stat))),
            }
        )
    table = pd.DataFrame(rows)
    pvalues = table.set_index("factor")["two_sided_p_value"]
    table["bh_adjusted_p"] = table["factor"].map(benjamini_hochberg(pvalues))
    table["by_adjusted_p"] = table["factor"].map(benjamini_yekutieli(pvalues))
    discovery_rate = float(config["inference"]["discovery_rate"])
    table["bh_survives"] = table["bh_adjusted_p"].le(discovery_rate)
    table["by_survives"] = table["by_adjusted_p"].le(discovery_rate)
    return table


def build_dollar_volume_weighted_robustness(
    selected: str,
    prices: pd.DataFrame,
    raw_close: pd.DataFrame,
    signals: dict[str, pd.DataFrame],
    eligibility: pd.DataFrame,
    half_spread: pd.DataFrame,
    daily_volatility: pd.DataFrame,
    adv: pd.DataFrame,
    config: dict[str, object],
) -> dict[str, object]:
    spec = VARIANT_SPECS[selected]
    weights = build_decile_portfolio(
        signals[spec.signal],
        eligibility,
        frequency=spec.frequency,
        value_weights=adv,
        maximum_name_weight=0.05,
    )
    stock_returns = prices.pct_change(fill_method=None)
    weights = _variant_weights(
        weights,
        stock_returns,
        scaled=spec.scaled,
        portfolio_config=config["portfolio"],
    )
    coefficients = daily_cost_coefficients(
        weights,
        stock_returns,
        half_spread,
        daily_volatility,
        adv,
        raw_close,
        **_cost_kwargs(config),
    )
    study = config["study"]
    evaluated = apply_costs(
        coefficients,
        aum=float(study["reference_aum"]),
        impact_coefficient=float(config["costs"]["impact_coefficient"]),
    )
    sample = _window_sample(evaluated, str(study["test_start"]), str(study["test_end"]))
    return {
        "status": "computed",
        "variant": selected,
        "observations": int(len(sample)),
        "net_annualized_sharpe": annualized_sharpe(sample["net_return"]),
    }


def build_implementation_lag_robustness(
    selected: str,
    prices: pd.DataFrame,
    raw_close: pd.DataFrame,
    signals: dict[str, pd.DataFrame],
    eligibility: pd.DataFrame,
    half_spread: pd.DataFrame,
    daily_volatility: pd.DataFrame,
    adv: pd.DataFrame,
    sharpe_variance: float,
    config: dict[str, object],
) -> pd.DataFrame:
    """Evaluate the selected variant with one additional trading-day delay."""
    spec = VARIANT_SPECS[selected]
    stock_returns = prices.pct_change(fill_method=None)
    base_weights = build_decile_portfolio(
        signals[spec.signal],
        eligibility,
        frequency=spec.frequency,
    )
    weights = _variant_weights(
        base_weights,
        stock_returns,
        scaled=spec.scaled,
        portfolio_config=config["portfolio"],
        implementation_lag_days=1,
    )
    coefficients = daily_cost_coefficients(
        weights,
        stock_returns,
        half_spread,
        daily_volatility,
        adv,
        raw_close,
        **_cost_kwargs(config),
    )
    study = config["study"]
    evaluated = apply_costs(
        coefficients,
        aum=float(study["reference_aum"]),
        impact_coefficient=float(config["costs"]["impact_coefficient"]),
    )
    sample = _window_sample(evaluated, str(study["test_start"]), str(study["test_end"]))
    row = {
        "variant": selected,
        "implementation_lag_days": 1,
        **variant_statistics(
            sample,
            sharpe_variance=sharpe_variance,
            n_trials=int(config["inference"]["trials"]),
        ),
    }
    return pd.DataFrame([row])


def _cumulative_payload(evaluated_samples: dict[str, pd.DataFrame]) -> dict[str, object]:
    union = pd.DatetimeIndex([])
    curves: dict[str, pd.Series] = {}
    for name in VARIANT_ORDER:
        curve = (1.0 + evaluated_samples[name]["net_return"].fillna(0.0)).cumprod()
        curves[name] = curve
        union = union.union(curve.index)
    return {
        "dates": [date.date().isoformat() for date in union],
        "variants": {
            name: [round(float(value), 8) if np.isfinite(value) else None for value in curve.reindex(union)]
            for name, curve in curves.items()
        },
    }


def render_research_figures(out_dir: Path) -> None:
    """Render the four registered figures strictly from persisted artifacts."""
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = json.loads((out_dir / "summary.json").read_text())
    test_table = pd.read_csv(out_dir / "variants_test.csv")
    capacity = pd.read_csv(out_dir / "capacity.csv")
    crashes = pd.read_csv(out_dir / "crashes.csv")

    cumulative = summary["cumulative_net_returns"]
    dates = pd.to_datetime(cumulative["dates"])
    selected = summary.get("selected_variant")
    fig, ax = plt.subplots(figsize=(12, 7))
    for name in VARIANT_ORDER:
        is_selected = name == selected
        label = f"{name} (selected)" if is_selected else name
        ax.plot(
            dates,
            cumulative["variants"][name],
            linewidth=3.0 if is_selected else 1.1,
            alpha=1.0 if is_selected else 0.65,
            label=label,
            zorder=3 if is_selected else 2,
        )
    ax.axhline(1.0, color="black", linewidth=0.8)
    ax.set_title("Test-window cumulative net returns")
    ax.set_ylabel("Growth of one unit")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "research_cumulative_net.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for leg, group in capacity.groupby("leg", sort=False):
        ax.plot(group["aum"], group["net_sharpe"], label=leg if leg == "portfolio" else f"{leg} leg")
    if "break_even_aum" in capacity.columns:
        break_even = capacity.loc[capacity["leg"].eq("portfolio"), "break_even_aum"].dropna()
        if not break_even.empty:
            value = float(break_even.iloc[0])
            ax.axvline(
                value,
                color="grey",
                linestyle="--",
                linewidth=1.0,
                label=f"portfolio break-even {_compact_dollars(value)}",
            )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: _compact_dollars(value)))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Assets under management")
    ax.set_ylabel("Net annualized Sharpe")
    ax.set_title("Square-root-impact capacity")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "research_capacity.png", dpi=180)
    plt.close(fig)

    windows = crashes.loc[crashes["event_type"].eq("window")].copy()
    if {"start", "end"}.issubset(windows.columns):
        windows["label"] = [
            crash_window_label(start, end) for start, end in zip(windows["start"], windows["end"], strict=True)
        ]
    else:
        windows["label"] = windows["event"].astype(str)
    labels = list(dict.fromkeys(windows["label"]))
    variants = list(dict.fromkeys(windows["variant"]))
    window_ends = (
        windows.drop_duplicates("label").set_index("label")["end"]
        if "end" in windows.columns
        else pd.Series(dtype=object)
    )
    first_live_dates = summary.get("first_live_dates", {})
    width = 0.8 / len(variants)
    centers = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 6))
    for offset, variant in enumerate(variants):
        values = (
            windows.loc[windows["variant"].eq(variant)]
            .set_index("label")["cumulative_net_return"]
            .reindex(labels)
            .to_numpy(dtype=float)
        )
        positions = centers + (offset - (len(variants) - 1) / 2.0) * width
        # Reuse each variant's colour from the cumulative-return figure.
        color = f"C{VARIANT_ORDER.index(variant)}" if variant in VARIANT_ORDER else None
        ax.bar(positions, np.nan_to_num(values), width=width, label=variant, color=color)
        live_from = first_live_dates.get(variant)
        for position, value, label in zip(positions, values, labels, strict=True):
            if np.isfinite(value):
                continue
            starts_later = (
                live_from is not None
                and label in window_ends.index
                and pd.Timestamp(live_from) > pd.Timestamp(window_ends[label])
            )
            note = f"not live until {pd.Timestamp(live_from):%b %Y}" if starts_later else "no positions"
            ax.text(position, 0.01, note, rotation=90, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(centers, labels=labels)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Cumulative net return")
    ax.set_title("Registered crash windows")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "research_crashes.png", dpi=180)
    plt.close(fig)

    positions = np.arange(len(test_table))
    sharpe = test_table["net_annualized_sharpe"].to_numpy(dtype=float)
    lower = test_table["net_sharpe_ci_lower"].to_numpy(dtype=float)
    upper = test_table["net_sharpe_ci_upper"].to_numpy(dtype=float)
    is_selected = test_table["variant"].eq(selected).to_numpy()
    fig, ax = plt.subplots(figsize=(12, 6))
    for mask, color, label in ((~is_selected, "tab:blue", "other variants"), (is_selected, "tab:green", "selected variant")):
        if mask.any():
            ax.errorbar(
                positions[mask],
                sharpe[mask],
                yerr=np.vstack([sharpe[mask] - lower[mask], upper[mask] - sharpe[mask]]),
                fmt="o",
                capsize=4,
                color=color,
                label=label,
            )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(positions, labels=test_table["variant"], rotation=35, ha="right")
    for tick, selected_tick in zip(ax.get_xticklabels(), is_selected, strict=True):
        if selected_tick:
            tick.set_fontweight("bold")
    ax.set_ylabel("Annualized net Sharpe")
    ax.set_title("Test-window net Sharpe and 95% intervals")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "research_sharpe_ci.png", dpi=180)
    plt.close(fig)


def crash_window_label(start: str, end: str) -> str:
    """Name a crash window by its calendar span, for example "Mar-May 2009"."""
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first.year == last.year and (first.month, last.month) == (1, 12):
        return str(first.year)
    if first.year == last.year and first.month == last.month:
        return first.strftime("%b %Y")
    if first.year == last.year:
        return f"{first.strftime('%b')}-{last.strftime('%b %Y')}"
    return f"{first.strftime('%b %Y')}-{last.strftime('%b %Y')}"


def _compact_dollars(value: float) -> str:
    """Format a dollar amount compactly, for example $12.9M or $1B."""
    if abs(value) >= 1e9:
        return f"${value / 1e9:.3g}B"
    if abs(value) >= 1e6:
        return f"${value / 1e6:.3g}M"
    return f"${value:,.0f}"


def run_study(panel_dir: Path, french_dir: Path, out_dir: Path, config_path: Path) -> dict[str, object]:
    config = load_study_config(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (
        prices,
        raw_close,
        eligibility,
        eligibility_changes,
        half_spread,
        daily_volatility,
        adv,
        monthly_factors,
        daily_momentum,
    ) = load_study_inputs(panel_dir, french_dir, config)
    signals = build_study_signals(prices, monthly_factors, config)
    coefficients = build_variant_coefficients(
        prices,
        raw_close,
        signals,
        eligibility,
        half_spread,
        daily_volatility,
        adv,
        config,
    )
    selected, selection, sharpe_variance = select_variant(coefficients, config)
    test_table, evaluated_samples = build_test_table(coefficients, selected, sharpe_variance, config)
    half_spread_table, _ = build_test_table(
        coefficients,
        selected,
        sharpe_variance,
        config,
        spread_multiplier=0.5,
    )
    half_spread_table.insert(2, "spread_multiplier", 0.5)
    sensitivity = build_cost_sensitivity(coefficients[selected], config)
    capacity = build_capacity_table(coefficients[selected], config)
    crashes = build_crash_table(evaluated_samples, daily_momentum, config)
    zoo = build_context_zoo(prices, raw_close, eligibility, half_spread, daily_volatility, adv, config)
    robustness = build_dollar_volume_weighted_robustness(
        selected,
        prices,
        raw_close,
        signals,
        eligibility,
        half_spread,
        daily_volatility,
        adv,
        config,
    )
    implementation_lag = build_implementation_lag_robustness(
        selected,
        prices,
        raw_close,
        signals,
        eligibility,
        half_spread,
        daily_volatility,
        adv,
        sharpe_variance,
        config,
    )

    write_csv(selection, out_dir / "variants_selection.csv", index=False)
    write_csv(test_table, out_dir / "variants_test.csv", index=False)
    write_csv(half_spread_table, out_dir / "spread_half_robustness.csv", index=False)
    write_csv(implementation_lag, out_dir / "implementation_lag_robustness.csv", index=False)
    write_csv(sensitivity, out_dir / "costs_sensitivity.csv", index=False)
    write_csv(capacity, out_dir / "capacity.csv", index=False)
    write_csv(crashes, out_dir / "crashes.csv", index=False)
    write_csv(zoo, out_dir / "zoo.csv", index=False)
    write_csv(eligibility_changes, out_dir / "eligibility_changes_by_year.csv", index=False)
    first_live_dates = {
        name: frame.index[frame["gross_exposure"].gt(0.0)].min().date().isoformat()
        for name, frame in coefficients.items()
    }
    summary = {
        "selected_variant": selected,
        "trial_count": len(VARIANT_ORDER),
        "reference_aum": float(config["study"]["reference_aum"]),
        "selection_sharpe_variance": sharpe_variance,
        "selection_window": [str(config["study"]["selection_start"]), str(config["study"]["selection_end"])],
        "test_window": [str(config["study"]["test_start"]), str(config["study"]["test_end"])],
        "first_live_dates": first_live_dates,
        "dollar_volume_weighted_robustness": robustness,
        "cumulative_net_returns": _cumulative_payload(
            {
                name: _window_sample(
                    sample,
                    str(config["study"]["test_start"]),
                    str(config["study"]["test_end"]),
                )
                for name, sample in evaluated_samples.items()
            }
        ),
    }
    write_json(summary, out_dir / "summary.json")
    render_research_figures(out_dir)
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the preregistered momentum study.")
    parser.add_argument("--panel-dir", required=True, type=Path)
    parser.add_argument("--french-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_study(args.panel_dir, args.french_dir, args.out_dir, args.config)
    print(f"selected variant: {summary['selected_variant']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CONTEXT_FACTOR_ORDER",
    "VARIANT_ORDER",
    "build_context_zoo",
    "build_implementation_lag_robustness",
    "build_study_signals",
    "build_test_table",
    "build_variant_coefficients",
    "eligibility_changes_by_year",
    "load_study_config",
    "main",
    "price_only_context_signals",
    "render_research_figures",
    "run_study",
    "select_variant",
    "variant_statistics",
]
