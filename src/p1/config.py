from __future__ import annotations

from pathlib import Path

import yaml


DRIVE_ROOT = Path("/Volumes/Crucial X9")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "p1_config.yaml"


def _coerce_path(value: str | Path) -> Path:
    return value if isinstance(value, Path) else Path(str(value))


def load_config(path: str | Path | None = None) -> dict:
    config_path = _coerce_path(path) if path else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(config_path.read_text()) or {}

    defaults = {
        "data_mode": "real",
        "cache_dir": str(DRIVE_ROOT / "data" / "market_data" / "p1"),
        "results_dir": str(REPO_ROOT / "results"),
        "alpha_trace_dir": str(REPO_ROOT / "docs" / "alpha_engine_trace"),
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
    config["cache_dir"] = _coerce_path(config["cache_dir"])
    config["results_dir"] = _coerce_path(config["results_dir"])
    config["alpha_trace_dir"] = _coerce_path(config["alpha_trace_dir"])
    return config
