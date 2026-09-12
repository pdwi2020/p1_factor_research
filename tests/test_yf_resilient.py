from __future__ import annotations

import json
import sys
import time
import types

import pandas as pd
import requests
from pandas.testing import assert_frame_equal

from p1.yf_resilient import ResilientYFinance


def _history_frame(start: str, end: str) -> pd.DataFrame:
    index = pd.date_range(start=start, end=end, freq="D", name="date")
    base = pd.Series(range(len(index)), index=index, dtype="float64")
    return pd.DataFrame(
        {
            "Open": 100.0 + base,
            "High": 101.0 + base,
            "Low": 99.0 + base,
            "Close": 100.5 + base,
            "Adj Close": 100.25 + base,
            "Volume": 1_000_000 + base.astype("int64"),
        },
        index=index,
    )


def _install_fake_yfinance(monkeypatch, history_fn, rate_limit_error=RuntimeError):
    class FakeTicker:
        def __init__(self, ticker: str):
            self.ticker = ticker

        def history(self, start: str, end: str, interval: str = "1d", auto_adjust: bool = False):
            return history_fn(self.ticker, start, end, interval, auto_adjust)

    fake_module = types.SimpleNamespace(
        Ticker=FakeTicker,
        exceptions=types.SimpleNamespace(YFRateLimitError=rate_limit_error),
    )
    monkeypatch.setitem(sys.modules, "yfinance", fake_module)


def test_cache_hit_avoids_network(tmp_path, monkeypatch):
    calls = {"count": 0}

    def history_fn(ticker, start, end, interval, auto_adjust):
        calls["count"] += 1
        return _history_frame(start, end)

    _install_fake_yfinance(monkeypatch, history_fn)
    client = ResilientYFinance(cache_dir=tmp_path, jitter=False)

    first = client.download_one("AAPL", "2024-01-01", "2024-03-01")
    second = client.download_one("AAPL", "2024-01-01", "2024-03-01")

    assert calls["count"] == 1
    assert_frame_equal(first, second)


def test_cache_miss_on_range_extension(tmp_path, monkeypatch):
    calls = {"count": 0}

    def history_fn(ticker, start, end, interval, auto_adjust):
        calls["count"] += 1
        return _history_frame(start, end)

    _install_fake_yfinance(monkeypatch, history_fn)
    client = ResilientYFinance(cache_dir=tmp_path, jitter=False)

    client.download_one("AAPL", "2024-01-01", "2024-03-01")
    client.download_one("AAPL", "2023-01-01", "2024-03-01")

    assert calls["count"] == 2


def test_backoff_delay_schedule(tmp_path):
    client = ResilientYFinance(cache_dir=tmp_path, jitter=False, backoff_base=2.0, backoff_cap_sec=5.0)

    delays = [client._backoff_delay(attempt) for attempt in range(5)]

    assert delays == sorted(delays)
    assert max(delays) <= 5.0


def test_rate_limit_error_detection(tmp_path, monkeypatch):
    class FakeYFRateLimitError(Exception):
        pass

    _install_fake_yfinance(monkeypatch, lambda *args: _history_frame("2024-01-01", "2024-01-02"), FakeYFRateLimitError)
    client = ResilientYFinance(cache_dir=tmp_path, jitter=False)

    http_error = requests.HTTPError("HTTP 429")
    http_error.response = types.SimpleNamespace(status_code=429)

    assert client._is_rate_limit_error(FakeYFRateLimitError("429")) is True
    assert client._is_rate_limit_error(Exception("Too Many Requests")) is True
    assert client._is_rate_limit_error(http_error) is True
    assert client._is_rate_limit_error(Exception("rate limit exceeded")) is True
    assert client._is_rate_limit_error(ValueError("bad range")) is False


def test_resume_skips_completed(tmp_path, monkeypatch):
    calls = {"T1": 0, "T2": 0, "T3": 0}

    def history_fn(ticker, start, end, interval, auto_adjust):
        calls[ticker] += 1
        if ticker == "T2":
            return pd.DataFrame()
        return _history_frame(start, end)

    _install_fake_yfinance(monkeypatch, history_fn)
    client = ResilientYFinance(cache_dir=tmp_path, jitter=False)

    first = client.download_many(["T1", "T2", "T3"], "2024-01-01", "2024-01-05")
    second = client.download_many(["T1", "T2", "T3"], "2024-01-01", "2024-01-05")

    assert first["T2"].empty
    assert second["T2"].empty
    assert calls == {"T1": 1, "T2": 2, "T3": 1}


def test_per_host_rate_limit_enforced(tmp_path, monkeypatch):
    def history_fn(ticker, start, end, interval, auto_adjust):
        return _history_frame(start, end)

    _install_fake_yfinance(monkeypatch, history_fn)
    client = ResilientYFinance(cache_dir=tmp_path, jitter=False, per_host_rate_limit_sec=0.02)

    started = time.monotonic()
    client.download_one("AAPL", "2024-01-01", "2024-01-05")
    client.download_one("MSFT", "2024-01-01", "2024-01-05")
    elapsed = time.monotonic() - started

    assert elapsed >= 0.02


def test_empty_dataframe_is_permanent_failure(tmp_path, monkeypatch):
    calls = {"count": 0}

    def history_fn(ticker, start, end, interval, auto_adjust):
        calls["count"] += 1
        return pd.DataFrame()

    _install_fake_yfinance(monkeypatch, history_fn)
    client = ResilientYFinance(cache_dir=tmp_path, jitter=False, max_retries=4)

    frame = client.download_one("BAD", "2024-01-01", "2024-01-05")
    progress = json.loads((tmp_path / "progress.json").read_text())

    assert frame.empty
    assert calls["count"] == 1
    assert progress["permanent_failures"]["BAD"] == "empty dataframe"


def test_offline_mode_serves_partial_cache_without_network(tmp_path, monkeypatch):
    calls = {"count": 0}

    def history_fn(ticker, start, end, interval, auto_adjust):
        calls["count"] += 1
        return _history_frame(start, end)

    _install_fake_yfinance(monkeypatch, history_fn)
    ResilientYFinance(cache_dir=tmp_path, jitter=False).download_one("LATE", "2024-02-01", "2024-03-01")
    offline = ResilientYFinance(cache_dir=tmp_path, jitter=False, offline=True)

    cached = offline.download_one("LATE", "2024-01-01", "2024-03-01")
    missing = offline.download_one("NONE", "2024-01-01", "2024-03-01")

    assert calls["count"] == 1
    assert cached.index.min() == pd.Timestamp("2024-02-01")
    assert missing.empty
