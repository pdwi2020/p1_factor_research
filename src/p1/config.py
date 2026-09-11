from __future__ import annotations

import os
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "p1_config.yaml"


def _coerce_path(value: str | Path) -> Path:
    path = value if isinstance(value, Path) else Path(str(value))
    return path.expanduser()


def _environment_root(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return (_coerce_path(value) if value else default).resolve()


def _resolve_path(value: str | Path, root: Path) -> Path:
    path = _coerce_path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_config(path: str | Path | None = None) -> dict:
    config_path = _coerce_path(path) if path else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(config_path.read_text()) or {}
    data_root = _environment_root("P1_DATA_DIR", REPO_ROOT / "data")
    results_root = _environment_root("P1_RESULTS_DIR", REPO_ROOT / "results")

    defaults = {
        "data_mode": "real",
        "cache_dir": "market_data/p1",
        "results_dir": ".",
        "alpha_trace_dir": "docs/alpha_engine_trace",
        "universe_source": "sec_company_tickers_exchange",
        "universe_source_url": "https://www.sec.gov/files/company_tickers_exchange.json",
        "sec_submissions_url_template": "https://data.sec.gov/submissions/CIK{cik:010d}.json",
        "sec_companyfacts_url_template": "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
        "user_agent": "Paritosh Dwivedi p1factorresearch@example.com",
        "exchanges": ["Nasdaq", "NYSE", "NYSE American"],
        "universe_size": 3000,
        "universe_seed_limit": None,
        "seed_tickers": None,
        "price_batch_size": 75,
        "metadata_workers": 8,
        "snapshot_period": "3mo",
        "cost_halfspread_bps": 5,
        "cost_slippage_bps": 3,
        "borrow_cost_annual_bps": 50,
        "winsorize_pct": [1, 99],
        "cv_n_folds": 5,
        "cv_embargo_weeks": 2,
        "data_start": "2010-01-01",
        "data_end": "2024-12-31",
        "test_start": "2020-01-01",
        "min_market_cap_m": 50,
        "min_price": 5,
        "min_adtv_m": 1.0,
    }
    config = {**defaults, **raw}
    config["cache_dir"] = _resolve_path(config["cache_dir"], data_root)
    config["results_dir"] = _resolve_path(config["results_dir"], results_root)
    config["alpha_trace_dir"] = _resolve_path(config["alpha_trace_dir"], REPO_ROOT)
    return config
