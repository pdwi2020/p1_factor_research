from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay
from rich.console import Console

from .backtest import run_backtest
from .capacity import estimate_capacity
from .config import DEFAULT_CONFIG_PATH, load_config
from .deflated_sharpe import bonferroni_threshold, deflated_sharpe_ratio
from .factors import align_factors, build_factor_zoo, compute_accruals, compute_sue
from .metrics import fama_macbeth, ic_decay, information_coefficient, max_drawdown, sharpe_ratio
from .multiple_testing import screen_factor_zoo
from .portfolio import long_short_weights, quintile_sort
from .preprocess import full_preprocess
from .risk_model import BARRAStyleRiskModel
from .zoo_support import build_risk_exposures, cross_validated_factor_returns, prepare_zoo_fundamentals


REQUIRED_REAL_CACHES = ("universe", "prices", "earnings", "balance_sheet")


def _next_business_day(value: str | pd.Timestamp) -> pd.Timestamp:
    return (pd.Timestamp(value).normalize() + BDay(1)).normalize()


def _json_default(value):
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable.")


def _as_panel(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    if not isinstance(frame.index, pd.MultiIndex):
        if {"date", "ticker"}.issubset(frame.columns):
            frame = frame.set_index(["date", "ticker"])
        else:
            raise ValueError("Expected a MultiIndex on ['date', 'ticker'] or explicit date/ticker columns.")
    date_index = pd.DatetimeIndex(pd.to_datetime(frame.index.get_level_values("date")))
    if date_index.tz is not None:
        date_index = date_index.tz_localize(None)
    ticker_index = frame.index.get_level_values("ticker").astype(str)
    frame.index = pd.MultiIndex.from_arrays([date_index, ticker_index], names=["date", "ticker"])
    return frame.sort_index()


def _price_column(frame: pd.DataFrame) -> str:
    for candidate in ("adj_close", "close"):
        if candidate in frame.columns:
            return candidate
    raise KeyError("Expected either 'adj_close' or 'close' in prices data.")


def _read_real_cache(config: dict, name: str) -> pd.DataFrame:
    return pd.read_parquet(config["cache_dir"] / f"{name}.parquet")


def _load_sector_map(config: dict, universe_df: pd.DataFrame) -> dict[str, str]:
    sector_map_path = config["cache_dir"] / "sector_map.json"
    if sector_map_path.exists():
        payload = json.loads(sector_map_path.read_text())
        return {str(key): str(value) for key, value in payload.items()}
    if "sector" in universe_df.columns:
        return {
            str(row["ticker"]): str(row.get("sector") or "Unknown")
            for _, row in universe_df[["ticker", "sector"]].drop_duplicates(subset=["ticker"]).iterrows()
        }
    tickers = universe_df["ticker"].astype(str).tolist() if "ticker" in universe_df.columns else []
    return {ticker: "Unknown" for ticker in tickers}


def _load_real_inputs(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    missing = [name for name in REQUIRED_REAL_CACHES if not (config["cache_dir"] / f"{name}.parquet").exists()]
    if missing:
        missing_list = ", ".join(f"{name}.parquet" for name in missing)
        raise FileNotFoundError(
            f"Missing required real-data caches in {config['cache_dir']}: {missing_list}. "
            "Run `make download` or set `data_mode: synthetic` in configs/p1_config.yaml."
        )

    universe_df = _read_real_cache(config, "universe")
    prices_df = _as_panel(_read_real_cache(config, "prices"))
    earnings_df = _as_panel(_read_real_cache(config, "earnings"))
    balance_sheet_df = _as_panel(_read_real_cache(config, "balance_sheet"))
    sector_map = _load_sector_map(config, universe_df)
    return universe_df, prices_df, earnings_df, balance_sheet_df, sector_map


def _synthetic_data(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range(config["data_start"], config["data_end"])
    tickers = [f"TICK{i:03d}" for i in range(1, 51)]
    sectors = ["Technology", "Financials", "Health Care", "Industrials", "Energy"]
    sector_map = {ticker: sectors[i % len(sectors)] for i, ticker in enumerate(tickers)}

    universe_rows: list[dict[str, object]] = []
    price_rows: list[dict[str, object]] = []
    for ticker_idx, ticker in enumerate(tickers):
        base_price = 20.0 + ticker_idx
        latent_quality = rng.normal(0.0, 0.6)
        level = base_price
        market_cap_m = 250.0 + 35.0 * ticker_idx
        for step, date in enumerate(dates):
            drift = 0.00025 + 0.00008 * latent_quality
            shock = rng.normal(drift, 0.018)
            level *= 1.0 + shock
            volume = int(rng.integers(600_000, 5_500_000))
            adtv_m = (level * volume) / 1_000_000.0
            price_rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "open": level * (1.0 - rng.normal(0.0, 0.002)),
                    "high": level * (1.0 + abs(rng.normal(0.0, 0.004))),
                    "low": level * (1.0 - abs(rng.normal(0.0, 0.004))),
                    "close": level,
                    "adj_close": level,
                    "volume": volume,
                    "adtv_m": adtv_m,
                    "market_cap_m": market_cap_m + 0.015 * step,
                }
            )

        universe_rows.append(
            {
                "ticker": ticker,
                "exchange": "SYNTH",
                "cik": 100000 + ticker_idx,
                "name": ticker,
                "price": price_rows[-1]["close"],
                "adtv_m": price_rows[-1]["adtv_m"],
                "market_cap_m": market_cap_m,
                "sector": sector_map[ticker],
                "sic": None,
            }
        )

    quarterly_dates = pd.date_range(
        pd.Timestamp(config["data_start"]) - pd.DateOffset(years=2),
        config["data_end"],
        freq="QE",
    )
    annual_dates = pd.date_range(
        pd.Timestamp(config["data_start"]) - pd.DateOffset(years=2),
        config["data_end"],
        freq="YE",
    )

    earnings_rows: list[dict[str, object]] = []
    balance_rows: list[dict[str, object]] = []
    for ticker_idx, ticker in enumerate(tickers):
        surprise_scale = 0.015 + 0.001 * (ticker_idx % 7)
        assets_level = 700.0 + 25.0 * ticker_idx

        for period_idx, report_date in enumerate(quarterly_dates):
            earnings_date = report_date + pd.Timedelta(days=28 + (period_idx % 12))
            expected_eps = 0.85 + 0.018 * period_idx
            actual_eps = expected_eps + rng.normal(0.0, surprise_scale)
            earnings_rows.append(
                {
                    "date": _next_business_day(earnings_date),
                    "ticker": ticker,
                    "earnings_date": pd.Timestamp(earnings_date).normalize(),
                    "actual_eps": actual_eps,
                    "expected_eps": expected_eps,
                }
            )

        for period_idx, report_date in enumerate(annual_dates):
            filing_date = report_date + pd.Timedelta(days=60 + (period_idx % 5))
            current_assets = 180.0 + 8.0 * period_idx + rng.normal(0.0, 5.0)
            cash = 25.0 + rng.normal(0.0, 2.0)
            current_liabilities = 95.0 + 6.0 * period_idx + rng.normal(0.0, 4.0)
            short_term_debt = 18.0 + rng.normal(0.0, 1.5)
            taxes_payable = 7.0 + rng.normal(0.0, 0.8)
            depreciation = 5.0 + rng.normal(0.0, 0.4)
            total_assets = assets_level + 18.0 * period_idx
            balance_rows.append(
                {
                    "date": _next_business_day(filing_date),
                    "ticker": ticker,
                    "report_date": pd.Timestamp(report_date).normalize(),
                    "filing_date": pd.Timestamp(filing_date).normalize(),
                    "current_assets": current_assets,
                    "cash": cash,
                    "current_liabilities": current_liabilities,
                    "short_term_debt": short_term_debt,
                    "taxes_payable": taxes_payable,
                    "depreciation": depreciation,
                    "total_assets": total_assets,
                }
            )

    universe_df = pd.DataFrame(universe_rows).sort_values("ticker").reset_index(drop=True)
    prices_df = pd.DataFrame(price_rows).set_index(["date", "ticker"]).sort_index()
    earnings_df = pd.DataFrame(earnings_rows).set_index(["date", "ticker"]).sort_index()
    balance_sheet_df = pd.DataFrame(balance_rows).set_index(["date", "ticker"]).sort_index()
    return universe_df, prices_df, earnings_df, balance_sheet_df, sector_map


def _load_inputs(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    data_mode = str(config["data_mode"]).lower()
    if data_mode == "real":
        return _load_real_inputs(config)
    if data_mode == "synthetic":
        return _synthetic_data(config)
    raise ValueError("config['data_mode'] must be either 'real' or 'synthetic'.")


def _resample_weekly(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return panel

    frame = panel.reset_index().sort_values(["ticker", "date"])
    price_col = _price_column(frame)
    pieces: list[pd.DataFrame] = []
    for ticker, group in frame.groupby("ticker", sort=False):
        weekly = group.set_index("date").resample("W-FRI").last()
        weekly = weekly.dropna(subset=[price_col], how="all")
        weekly["ticker"] = ticker
        pieces.append(weekly.reset_index())

    weekly_panel = pd.concat(pieces, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    weekly_panel["forward_return"] = weekly_panel.groupby(level="ticker")[price_col].pct_change().shift(-1)
    return weekly_panel


def _segment_summary(
    usable: pd.DataFrame,
    backtest_frame: pd.DataFrame,
    feature_cols: list[str],
    n_trials: int,
) -> dict[str, object]:
    if usable.empty:
        return {
            "n_assets": 0,
            "n_observations": 0,
            "rank_ic": 0.0,
            "pearson_ic": 0.0,
            "gross_sharpe": 0.0,
            "raw_sharpe": 0.0,
            "net_sharpe": 0.0,
            "max_drawdown": 0.0,
            "deflated_sharpe_ratio": 0.0,
            "fama_macbeth": {"coefficients": {}, "t_stats": {}, "n_periods": 0},
            "average_turnover": 0.0,
            "average_transaction_cost_bps": 0.0,
            "average_borrow_cost_bps": 0.0,
            "total_return": 0.0,
        }

    ic = information_coefficient(usable["signal"], usable["forward_return"])
    fama_macbeth_stats = fama_macbeth(usable[feature_cols], usable["forward_return"])

    net_returns = backtest_frame["net_return"].dropna()
    gross_returns = backtest_frame["gross_return"].dropna()
    cumulative = (1.0 + net_returns).cumprod() if not net_returns.empty else pd.Series(dtype=float)
    skewness = float(net_returns.skew()) if len(net_returns) > 2 else 0.0
    kurtosis = float(net_returns.kurtosis() + 3.0) if len(net_returns) > 3 else 3.0
    raw_sharpe = sharpe_ratio(net_returns, freq=52)
    dsr = deflated_sharpe_ratio(
        sharpe=raw_sharpe,
        n_trials=max(n_trials, 1),
        n_obs=max(int(net_returns.shape[0]), 2),
        skewness=skewness,
        kurtosis=kurtosis,
    )

    return {
        "n_assets": int(usable.index.get_level_values("ticker").nunique()),
        "n_observations": int(len(usable)),
        "rank_ic": ic["rank_ic"],
        "pearson_ic": ic["pearson_ic"],
        "gross_sharpe": sharpe_ratio(gross_returns, freq=52),
        "raw_sharpe": raw_sharpe,
        "net_sharpe": raw_sharpe,
        "max_drawdown": max_drawdown(cumulative),
        "deflated_sharpe_ratio": dsr,
        "fama_macbeth": fama_macbeth_stats,
        "average_turnover": float(backtest_frame["turnover"].mean()) if "turnover" in backtest_frame else 0.0,
        "average_transaction_cost_bps": float(backtest_frame["transaction_cost"].mean() * 10_000.0),
        "average_borrow_cost_bps": float(backtest_frame["borrow_cost"].mean() * 10_000.0),
        "total_return": float(cumulative.iloc[-1] - 1.0) if not cumulative.empty else 0.0,
    }


def _write_alpha_trace(config: dict, summary: dict[str, object]) -> None:
    trace_dir = config["alpha_trace_dir"]
    trace_dir.mkdir(parents=True, exist_ok=True)

    blueprint = {
        "project": "P1 Cross-Sectional Equity Factor Research",
        "status": "implemented",
        "references_ingested": [
            {
                "id": "lopez-de-prado-2018-afml",
                "title": "Advances in Financial Machine Learning",
                "topic": "purged walk-forward validation",
            },
            {
                "id": "bailey-lopez-de-prado-2014-dsr",
                "title": "The Deflated Sharpe Ratio",
                "topic": "multiple-testing adjustment",
            },
        ],
        "pipeline": {
            "data_mode": summary["data_mode"],
            "factors": ["sue", "accruals"],
            "preprocessing": ["winsorize_1_99", "sector_neutralize", "size_neutralize", "cross_sectional_zscore"],
            "portfolio": "weekly equal-weight Q5-Q1 long-short",
            "cost_model": summary["cost_model"],
        },
        "artifacts": [
            "results/summary.json",
            "results/processed_factors.csv",
            "results/portfolio_returns.csv",
            "results/cumulative_returns.csv",
            "results/ic_decay.csv",
            "docs/alpha_engine_trace/blueprint.json",
            "docs/alpha_engine_trace/ambiguity_log.md",
        ],
        "key_metrics": summary["overall"],
    }
    (trace_dir / "blueprint.json").write_text(json.dumps(blueprint, indent=2, default=_json_default))

    ambiguity_log = "\n".join(
        [
            "# P1 Ambiguity Log",
            "",
            "- Public free-data coverage varies by ticker; yfinance earnings calendars and SEC filings can be incomplete or late relative to institutional feeds.",
            "- Sector labels come from SEC SIC descriptions when available and fall back to `Unknown` otherwise.",
            "- Sloan accruals are filing-dated using SEC companyfacts annual records, which reduces lookahead bias but still depends on companyfacts completeness.",
            "- The pipeline reports Bonferroni-adjusted multiple-testing context for the two implemented factors only; it does not claim broader model-search control outside this repo.",
            "- The root drive note about Python 3.11 remains technical debt. P1 currently runs on the shared `/Volumes/Crucial X9/alpha_engine/.venv` Python 3.14.3 environment.",
        ]
    )
    (trace_dir / "ambiguity_log.md").write_text(ambiguity_log)


def run(config_path: str | Path | None = None) -> dict[str, object]:
    config = load_config(config_path or DEFAULT_CONFIG_PATH)
    console = Console()

    results_dir = config["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    universe_df, prices_df, earnings_df, balance_sheet_df, sector_map = _load_inputs(config)
    prices_df = prices_df.loc[(slice(pd.Timestamp(config["data_start"]), pd.Timestamp(config["data_end"])), slice(None)), :]

    sue = compute_sue(earnings_df)
    accruals = compute_accruals(balance_sheet_df)
    aligned_daily = align_factors(prices_df, sue, accruals)
    weekly_factor_frame = _resample_weekly(aligned_daily)

    feature_cols = [column for column in ("sue", "accruals") if column in weekly_factor_frame.columns]
    if not feature_cols:
        raise ValueError("No factor columns were available after aligning prices and fundamentals.")

    factor_inputs = weekly_factor_frame[feature_cols].dropna(how="all")
    if factor_inputs.empty:
        raise ValueError("Aligned factor panel is empty. Check cache coverage or use synthetic mode.")

    mktcap_series = weekly_factor_frame.get("market_cap_m", pd.Series(1.0, index=weekly_factor_frame.index))
    winsorize_pct = config["winsorize_pct"]
    processed = full_preprocess(
        factor_inputs,
        sector_map=sector_map,
        mktcap_series=mktcap_series.reindex(factor_inputs.index).fillna(1.0),
        lower_pct=winsorize_pct[0],
        upper_pct=winsorize_pct[1],
    )
    processed["signal"] = processed.mean(axis=1)

    usable = processed.join(weekly_factor_frame[["forward_return"]], how="inner").dropna(subset=["signal", "forward_return"])
    quintiles = quintile_sort(usable["signal"])
    weights = long_short_weights(quintiles)
    backtest = run_backtest(
        weights,
        usable["forward_return"],
        cost_bps=config["cost_halfspread_bps"] + config["cost_slippage_bps"],
        borrow_cost_annual_bps=config["borrow_cost_annual_bps"],
        freq=52,
    )

    returns_frame = pd.concat(
        [
            backtest.gross_returns,
            backtest.returns_series,
            backtest.turnover_series,
            backtest.transaction_costs,
            backtest.borrow_costs,
        ],
        axis=1,
    )
    overall_ic_decay = ic_decay(usable["signal"], usable["forward_return"], max_lag=12)
    test_start = pd.Timestamp(config["test_start"])

    usable_train = usable.loc[usable.index.get_level_values("date") < test_start]
    usable_test = usable.loc[usable.index.get_level_values("date") >= test_start]
    returns_train = returns_frame.loc[returns_frame.index < test_start]
    returns_test = returns_frame.loc[returns_frame.index >= test_start]

    summary = {
        "data_mode": config["data_mode"],
        "cache_dir": str(config["cache_dir"]),
        "results_dir": str(results_dir),
        "date_range": {
            "data_start": str(config["data_start"]),
            "data_end": str(config["data_end"]),
            "test_start": str(config["test_start"]),
        },
        "cost_model": {
            "halfspread_bps": config["cost_halfspread_bps"],
            "slippage_bps": config["cost_slippage_bps"],
            "borrow_cost_annual_bps": config["borrow_cost_annual_bps"],
        },
        "n_factor_trials": len(feature_cols),
        "bonferroni_alpha_5pct": bonferroni_threshold(0.05, max(len(feature_cols), 1)),
        "universe_size": int(universe_df["ticker"].nunique()) if "ticker" in universe_df.columns else 0,
        "overall": _segment_summary(usable, returns_frame, feature_cols, len(feature_cols)),
        "train": _segment_summary(usable_train, returns_train, feature_cols, len(feature_cols)),
        "test": _segment_summary(usable_test, returns_test, feature_cols, len(feature_cols)),
        "ic_decay_rank": {str(int(lag)): float(value) for lag, value in overall_ic_decay.items()},
    }

    processed.to_csv(results_dir / "processed_factors.csv")
    usable.join(quintiles, how="left").join(weights, how="left").to_csv(results_dir / "signal_panel.csv")
    returns_frame.to_csv(results_dir / "portfolio_returns.csv")
    backtest.cum_returns.to_csv(results_dir / "cumulative_returns.csv")
    overall_ic_decay.to_csv(results_dir / "ic_decay.csv")
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))

    _write_alpha_trace(config, summary)
    console.print(summary)
    return summary


def run_full_zoo_pipeline(config_path: str | Path | None = None) -> dict[str, object]:
    config = load_config(config_path or DEFAULT_CONFIG_PATH)
    results_dir = config["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    universe_df, prices_df, earnings_df, balance_sheet_df, sector_map = _load_inputs(config)
    prices_df = prices_df.loc[(slice(pd.Timestamp(config["data_start"]), pd.Timestamp(config["data_end"])), slice(None)), :]
    if prices_df.empty:
        raise ValueError("No prices were available in the requested date range.")

    fundamentals = prepare_zoo_fundamentals(prices_df, earnings_df, balance_sheet_df)
    factor_zoo = build_factor_zoo(prices_df, fundamentals)
    daily_panel = prices_df.join(factor_zoo, how="left")
    weekly_panel = _resample_weekly(daily_panel)
    factor_columns = [column for column in factor_zoo.columns if column in weekly_panel.columns]
    if not factor_columns:
        raise ValueError("Factor zoo generation produced no factor columns.")

    exposures = build_risk_exposures(weekly_panel, sector_map)
    risk_model = BARRAStyleRiskModel()
    risk_model.fit(weekly_panel["forward_return"], exposures)

    factor_return_map: dict[str, pd.Series] = {}
    turnover_map: dict[str, pd.Series] = {}
    cv_metrics: dict[str, dict[str, float | int]] = {}
    for factor in factor_columns:
        factor_returns, turnover_series, metrics = cross_validated_factor_returns(weekly_panel, factor, sector_map, config)
        factor_return_map[factor] = factor_returns
        turnover_map[factor] = turnover_series
        cv_metrics[factor] = metrics

    factor_returns_df = pd.concat(factor_return_map, axis=1).sort_index() if factor_return_map else pd.DataFrame()
    factor_returns_df.columns = factor_returns_df.columns.get_level_values(0) if not factor_returns_df.empty else []
    screen = screen_factor_zoo(factor_returns_df, n_bootstrap=1000, fdr_alpha=0.05)
    survivor_factors = [str(factor) for factor in screen.index[screen["survives_fdr"]]]

    price_col = _price_column(weekly_panel)
    capacity_input_adv = weekly_panel.groupby(level="date")["volume"].mean() if "volume" in weekly_panel.columns else pd.Series(
        1_000_000.0,
        index=factor_returns_df.index,
        dtype=float,
    )
    capacity_input_price = weekly_panel.groupby(level="date")[price_col].mean()
    capacity_reports: dict[str, list[dict[str, object]]] = {}
    for factor in survivor_factors:
        capacity_curve = estimate_capacity(
            alpha_series=factor_returns_df[factor],
            turnover_series=turnover_map[factor],
            adv_series=capacity_input_adv,
            price_series=capacity_input_price,
        )
        capacity_reports[factor] = capacity_curve.to_dict(orient="records")

    summary = {
        "data_mode": config["data_mode"],
        "universe_size": int(universe_df["ticker"].nunique()) if "ticker" in universe_df.columns else 0,
        "factor_columns": factor_columns,
        "risk_model": {
            "factor_return_columns": risk_model.factor_returns().columns.tolist(),
            "n_factor_return_periods": int(len(risk_model.factor_returns())),
            "specific_risk_dimension": int(risk_model.residual_covariance().shape[0]),
        },
        "cv_metrics": cv_metrics,
        "multiple_testing": {
            "fdr_alpha": 0.05,
            "survivor_count": int(len(survivor_factors)),
            "survivors": survivor_factors,
            "screen": screen.reset_index(names="factor").to_dict(orient="records"),
        },
        "capacity": capacity_reports,
        "assumptions": [
            "shares_outstanding is derived from market_cap_m divided by price when no explicit shares file is present",
            "book_equity is approximated as total_assets minus total_liabilities or current_liabilities in fixture mode",
            "income statement fields are synthesized from filing-dated EPS, derived shares, and book equity when no standalone income statement cache exists",
        ],
    }

    factor_zoo.to_csv(results_dir / "factor_zoo_daily.csv")
    factor_returns_df.to_csv(results_dir / "factor_zoo_factor_returns.csv")
    screen.to_csv(results_dir / "factor_zoo_screen.csv")
    (results_dir / "factor_zoo_results.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    return summary


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
