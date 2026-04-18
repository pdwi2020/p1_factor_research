from __future__ import annotations

import json
import sys
import types

import pandas as pd
from pandas.testing import assert_frame_equal

from p1 import data_loader as dl
from p1.data_loader import _read_cached, _write_json, _write_parquet, next_business_day
from p1.universe import Universe


def test_next_business_day_rolls_forward():
    assert next_business_day("2024-04-05") == pd.Timestamp("2024-04-08")
    assert next_business_day("2024-04-06") == pd.Timestamp("2024-04-08")


def test_parquet_cache_roundtrip(tmp_path):
    frame = pd.DataFrame({"ticker": ["AAA", "BBB"], "value": [1.0, 2.0]})
    path = tmp_path / "roundtrip.parquet"
    _write_parquet(frame, path)

    loaded = _read_cached(path)
    assert loaded is not None
    assert_frame_equal(loaded, frame)


def test_json_cache_roundtrip(tmp_path):
    payload = {"AAA": "Technology", "BBB": "Financials"}
    path = tmp_path / "sector_map.json"
    _write_json(payload, path)
    assert json.loads(path.read_text()) == payload


def test_universe_filter_applies_constraints():
    universe = Universe(min_mktcap_m=50, min_price=5, min_adtv_m=1.0)
    tickers = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC", "DDD"],
            "market_cap_m": [60.0, 40.0, 75.0, 90.0],
            "price": [8.0, 12.0, 4.0, 10.0],
            "adtv_m": [1.5, 1.8, 2.0, 0.8],
        }
    )

    assert universe.filter(tickers) == ["AAA"]


def test_fetch_exchange_directory_filters_and_caches(tmp_path, monkeypatch):
    config = {
        "cache_dir": tmp_path,
        "user_agent": "test-agent",
        "universe_source_url": "https://example.invalid/tickers.json",
        "exchanges": ["Nasdaq", "NYSE"],
    }
    payload = {
        "fields": ["ticker", "exchange", "cik", "name"],
        "data": [
            ["AAA", "Nasdaq", 1, "Alpha Co"],
            ["BBB", "NYSE", 2, "Beta ETF Trust"],
            ["CCC", "OTC", 3, "Gamma Co"],
        ],
    }

    monkeypatch.setattr(dl, "_session", lambda user_agent: object())
    monkeypatch.setattr(dl, "_get_json", lambda session, url: payload)

    frame = dl.fetch_exchange_directory(config)

    assert frame["ticker"].tolist() == ["AAA"]
    assert (tmp_path / "exchange_directory.parquet").exists()


def test_fetch_recent_market_snapshot_batches_and_caches(tmp_path, monkeypatch):
    config = {"cache_dir": tmp_path, "price_batch_size": 2, "snapshot_period": "3mo"}
    seed_universe = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"]})

    def fake_snapshot(batch, period):
        return pd.DataFrame(
            {
                "ticker": batch,
                "price": [10.0 + idx for idx, _ in enumerate(batch)],
                "adtv_m": [1.5 + idx for idx, _ in enumerate(batch)],
            }
        )

    monkeypatch.setattr(dl, "_latest_snapshot_for_batch", fake_snapshot)

    snapshot = dl.fetch_recent_market_snapshot(seed_universe, config)

    assert sorted(snapshot["ticker"].tolist()) == ["AAA", "BBB", "CCC"]
    assert (tmp_path / "market_snapshot.parquet").exists()


def test_fetch_market_caps_merges_cached_and_new_values(tmp_path, monkeypatch):
    cached = pd.DataFrame({"ticker": ["AAA"], "market_cap_m": [100.0]})
    cached.to_parquet(tmp_path / "market_caps.parquet")
    monkeypatch.setattr(dl, "_fetch_market_cap", lambda ticker: {"ticker": ticker, "market_cap_m": 200.0})

    frame = dl.fetch_market_caps(["AAA", "BBB"], cache_dir=tmp_path, workers=1)

    assert frame.sort_values("ticker")["market_cap_m"].tolist() == [100.0, 200.0]


def test_fetch_sec_metadata_writes_sector_and_filings(tmp_path, monkeypatch):
    config = {"cache_dir": tmp_path, "metadata_workers": 1}
    universe = pd.DataFrame({"ticker": ["AAA"], "cik": [1]})

    monkeypatch.setattr(
        dl,
        "_fetch_submissions_metadata",
        lambda row, config: (
            {"ticker": row["ticker"], "cik": row["cik"], "sector": "Technology", "sic": "3571"},
            [
                {
                    "ticker": row["ticker"],
                    "cik": row["cik"],
                    "form": "10-K",
                    "report_date": pd.Timestamp("2020-12-31"),
                    "filing_date": pd.Timestamp("2021-02-15"),
                    "effective_date": pd.Timestamp("2021-02-16"),
                }
            ],
        ),
    )

    sectors, filings = dl.fetch_sec_metadata(universe, config)

    assert sectors.loc[0, "sector"] == "Technology"
    assert len(filings) == 1
    assert json.loads((tmp_path / "sector_map.json").read_text()) == {"AAA": "Technology"}


def test_bootstrap_universe_filters_and_sorts(tmp_path, monkeypatch):
    config = {
        "cache_dir": tmp_path,
        "min_market_cap_m": 50,
        "min_price": 5,
        "min_adtv_m": 1.0,
        "universe_size": 2,
        "metadata_workers": 1,
    }
    seed_universe = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "exchange": ["NYSE", "NYSE", "NYSE"],
            "cik": [1, 2, 3],
            "name": ["AAA", "BBB", "CCC"],
        }
    )
    snapshot = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "price": [10.0, 6.0, 4.0],
            "adtv_m": [2.0, 1.5, 3.0],
        }
    )
    market_caps = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "market_cap_m": [120.0, 80.0, 200.0],
        }
    )
    sectors = pd.DataFrame({"ticker": ["AAA", "BBB"], "sector": ["Technology", "Financials"], "sic": ["3571", "6021"]})
    filings = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "cik": [1],
            "form": ["10-K"],
            "report_date": [pd.Timestamp("2020-12-31")],
            "filing_date": [pd.Timestamp("2021-02-15")],
            "effective_date": [pd.Timestamp("2021-02-16")],
        }
    )

    monkeypatch.setattr(dl, "fetch_exchange_directory", lambda config: seed_universe)
    monkeypatch.setattr(dl, "fetch_recent_market_snapshot", lambda seed_universe, config: snapshot)
    monkeypatch.setattr(dl, "fetch_market_caps", lambda tickers, cache_dir, workers: market_caps)
    monkeypatch.setattr(dl, "fetch_sec_metadata", lambda universe_df, config: (sectors, filings))

    universe, sector_map, returned_filings = dl.bootstrap_universe(config)

    assert universe["ticker"].tolist() == ["AAA", "BBB"]
    assert sector_map["AAA"] == "Technology"
    assert len(returned_filings) == 1


def test_download_prices_builds_panel_and_cache(tmp_path, monkeypatch):
    universe_df = pd.DataFrame({"ticker": ["AAA"], "market_cap_m": [150.0]})
    panel = pd.DataFrame(
        {
            "open": [10.0, 10.5],
            "high": [10.1, 10.6],
            "low": [9.9, 10.4],
            "close": [10.0, 10.5],
            "adj_close": [10.0, 10.5],
            "volume": [1_000_000, 1_100_000],
        },
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2021-01-04"), "AAA"), (pd.Timestamp("2021-01-05"), "AAA")],
            names=["date", "ticker"],
        ),
    )
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=lambda **kwargs: pd.DataFrame()))
    monkeypatch.setattr(dl, "_coerce_history", lambda raw, tickers: panel)

    prices = dl.download_prices(universe_df, "2021-01-01", "2021-01-31", tmp_path, batch_size=10)

    assert "market_cap_m" in prices.columns
    assert prices.iloc[-1]["market_cap_m"] == 150.0
    assert (tmp_path / "prices.parquet").exists()


def test_download_earnings_uses_business_day_effective_dates(tmp_path, monkeypatch):
    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def get_earnings_dates(self, limit=80):
            return pd.DataFrame(
                {
                    "Reported EPS": [1.2],
                    "EPS Estimate": [1.0],
                },
                index=[pd.Timestamp("2021-01-08")],
            )

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=FakeTicker))

    earnings = dl.download_earnings(pd.DataFrame({"ticker": ["AAA"]}), tmp_path)

    assert earnings.index[0][0] == pd.Timestamp("2021-01-11")
    assert earnings.iloc[0]["actual_eps"] == 1.2


def test_download_balance_sheet_extracts_companyfacts_rows(tmp_path, monkeypatch):
    config = {
        "cache_dir": tmp_path,
        "user_agent": "test-agent",
        "sec_companyfacts_url_template": "https://example.invalid/{cik}.json",
    }
    universe_df = pd.DataFrame({"ticker": ["AAA"], "cik": [1]})
    companyfacts = {
        "facts": {
            "us-gaap": {
                "AssetsCurrent": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2020-12-31", "filed": "2021-02-15", "val": 120.0}
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2020-12-31", "filed": "2021-02-15", "val": 20.0}
                        ]
                    }
                },
                "LiabilitiesCurrent": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2020-12-31", "filed": "2021-02-15", "val": 70.0}
                        ]
                    }
                },
                "ShortTermDebt": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2020-12-31", "filed": "2021-02-15", "val": 10.0}
                        ]
                    }
                },
                "TaxesPayableCurrent": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2020-12-31", "filed": "2021-02-15", "val": 5.0}
                        ]
                    }
                },
                "Depreciation": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2020-12-31", "filed": "2021-02-15", "val": 4.0}
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "fp": "FY", "end": "2020-12-31", "filed": "2021-02-15", "val": 250.0}
                        ]
                    }
                },
            }
        }
    }

    monkeypatch.setattr(dl, "_session", lambda user_agent: object())
    monkeypatch.setattr(dl, "_get_json", lambda session, url: companyfacts)

    balance_sheet = dl.download_balance_sheet(universe_df, tmp_path, config)

    assert balance_sheet.index[0][0] == pd.Timestamp("2021-02-16")
    assert balance_sheet.iloc[0]["total_assets"] == 250.0


def test_build_cache_orchestrates_downloads(tmp_path, monkeypatch):
    config = {
        "cache_dir": tmp_path,
        "data_start": "2020-01-01",
        "data_end": "2020-12-31",
        "price_batch_size": 10,
    }
    universe = pd.DataFrame({"ticker": ["AAA"], "sector": ["Technology"]})
    prices = pd.DataFrame({"close": [10.0]})
    earnings = pd.DataFrame({"actual_eps": [1.0]})
    balance_sheet = pd.DataFrame({"total_assets": [100.0]})
    filings = pd.DataFrame({"ticker": ["AAA"]})

    monkeypatch.setattr(dl, "load_config", lambda config_path=None: config)
    monkeypatch.setattr(dl, "bootstrap_universe", lambda config: (universe, {"AAA": "Technology"}, filings))
    monkeypatch.setattr(dl, "download_prices", lambda **kwargs: prices)
    monkeypatch.setattr(dl, "download_earnings", lambda **kwargs: earnings)
    monkeypatch.setattr(dl, "download_balance_sheet", lambda **kwargs: balance_sheet)

    summary = dl.build_cache()

    assert summary["prices_shape"] == (1, 1)
    assert summary["sector_coverage"] == 1
