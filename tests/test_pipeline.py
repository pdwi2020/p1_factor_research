from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from p1.pipeline import run


def _write_config(tmp_path: Path, **overrides) -> Path:
    config = {
        "data_mode": "real",
        "cache_dir": str(tmp_path / "cache"),
        "results_dir": str(tmp_path / "results"),
        "alpha_trace_dir": str(tmp_path / "trace"),
        "winsorize_pct": [1, 99],
        "cost_halfspread_bps": 5,
        "cost_slippage_bps": 3,
        "borrow_cost_annual_bps": 50,
        "data_start": "2019-01-01",
        "data_end": "2020-09-30",
        "test_start": "2020-01-01",
        "min_market_cap_m": 50,
        "min_price": 5,
        "min_adtv_m": 1.0,
    }
    config.update(overrides)
    serializable = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(serializable, sort_keys=False))
    return path


def _write_real_cache_fixture(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)

    tickers = [f"T{i:02d}" for i in range(10)]
    sectors = ["Technology", "Financials", "Health Care", "Industrials", "Energy"]
    universe = pd.DataFrame(
        {
            "ticker": tickers,
            "exchange": ["NYSE"] * len(tickers),
            "cik": list(range(100000, 100010)),
            "name": tickers,
            "price": [20.0 + i for i in range(len(tickers))],
            "adtv_m": [2.5 + 0.4 * i for i in range(len(tickers))],
            "market_cap_m": [150.0 + 25.0 * i for i in range(len(tickers))],
            "sector": [sectors[i % len(sectors)] for i in range(len(tickers))],
            "sic": [None] * len(tickers),
        }
    )
    universe.to_parquet(cache_dir / "universe.parquet")
    (cache_dir / "sector_map.json").write_text(json.dumps(dict(zip(universe["ticker"], universe["sector"], strict=False))))

    dates = pd.bdate_range("2019-01-01", "2020-09-30")
    price_rows: list[dict[str, object]] = []
    for idx, ticker in enumerate(tickers):
        level = 20.0 + idx
        quality = idx - 4.5
        for step, date in enumerate(dates):
            drift = 0.00025 + 0.00004 * quality + 0.0001 * np.sin(step / 5.0)
            level *= 1.0 + drift
            volume = 1_500_000 + idx * 25_000
            price_rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "open": level * 0.998,
                    "high": level * 1.004,
                    "low": level * 0.996,
                    "close": level,
                    "adj_close": level,
                    "volume": volume,
                    "adtv_m": (level * volume) / 1_000_000.0,
                    "market_cap_m": 150.0 + 25.0 * idx,
                }
            )

    prices = pd.DataFrame(price_rows).set_index(["date", "ticker"]).sort_index()
    prices.to_parquet(cache_dir / "prices.parquet")

    earnings_effective_dates = pd.to_datetime(
        ["2019-02-15", "2019-05-15", "2019-08-15", "2019-11-15", "2020-02-14", "2020-05-15", "2020-08-14"]
    )
    earnings_rows: list[dict[str, object]] = []
    for idx, ticker in enumerate(tickers):
        quality = idx - 4.5
        for period_idx, effective_date in enumerate(earnings_effective_dates):
            expected_eps = 1.0 + 0.05 * period_idx
            actual_eps = expected_eps + 0.018 * quality + 0.003 * period_idx
            earnings_rows.append(
                {
                    "date": effective_date,
                    "ticker": ticker,
                    "earnings_date": effective_date - pd.Timedelta(days=1),
                    "actual_eps": actual_eps,
                    "expected_eps": expected_eps,
                }
            )

    earnings = pd.DataFrame(earnings_rows).set_index(["date", "ticker"]).sort_index()
    earnings.to_parquet(cache_dir / "earnings.parquet")

    balance_effective_dates = pd.to_datetime(["2018-03-01", "2019-03-01", "2020-03-02"])
    balance_rows: list[dict[str, object]] = []
    for idx, ticker in enumerate(tickers):
        quality = idx - 4.5
        for period_idx, effective_date in enumerate(balance_effective_dates):
            balance_rows.append(
                {
                    "date": effective_date,
                    "ticker": ticker,
                    "report_date": effective_date - pd.Timedelta(days=60),
                    "filing_date": effective_date - pd.Timedelta(days=1),
                    "current_assets": 140.0 + 5.0 * idx + 12.0 * period_idx + quality,
                    "cash": 20.0 + 0.5 * idx,
                    "current_liabilities": 85.0 + 4.0 * idx + 8.0 * period_idx - quality,
                    "short_term_debt": 10.0 + 0.4 * idx,
                    "taxes_payable": 5.0 + 0.2 * idx,
                    "depreciation": 4.0 + 0.1 * period_idx,
                    "total_assets": 260.0 + 10.0 * idx + 18.0 * period_idx,
                }
            )

    balance_sheet = pd.DataFrame(balance_rows).set_index(["date", "ticker"]).sort_index()
    balance_sheet.to_parquet(cache_dir / "balance_sheet.parquet")


def test_run_requires_real_cache(tmp_path):
    config_path = _write_config(tmp_path, data_mode="real", cache_dir=str(tmp_path / "missing-cache"))
    with pytest.raises(FileNotFoundError):
        run(config_path)


def test_run_synthetic_mode_writes_outputs(tmp_path):
    config_path = _write_config(
        tmp_path,
        data_mode="synthetic",
        data_start="2020-01-01",
        data_end="2020-06-30",
        test_start="2020-04-01",
    )
    summary = run(config_path)

    assert summary["data_mode"] == "synthetic"
    assert (tmp_path / "results" / "summary.json").exists()
    assert (tmp_path / "trace" / "blueprint.json").exists()
    assert summary["overall"]["n_assets"] > 0


def test_run_real_mode_with_cached_fixture(tmp_path):
    cache_dir = tmp_path / "cache"
    _write_real_cache_fixture(cache_dir)
    config_path = _write_config(tmp_path, data_mode="real", cache_dir=str(cache_dir))

    summary = run(config_path)

    assert summary["data_mode"] == "real"
    assert summary["overall"]["n_assets"] == 10
    assert summary["test"]["n_observations"] > 0
    assert (tmp_path / "results" / "portfolio_returns.csv").exists()
    assert (tmp_path / "trace" / "ambiguity_log.md").exists()
