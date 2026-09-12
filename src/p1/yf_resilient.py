"""Resilient yfinance client with exponential backoff, per-host rate limiting,
and persistent parquet cache. Survives HTTP 429 rate limits across overnight
runs. Drop-in supplement to `p1.data_loader` - existing callers unchanged.
"""
from __future__ import annotations

import json
import logging
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests


LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def _empty_history() -> pd.DataFrame:
    """Build an empty price frame with the expected schema."""
    frame = pd.DataFrame(columns=REQUIRED_COLUMNS)
    frame.index = pd.DatetimeIndex([], name="date")
    return frame


def _normalise_ticker(ticker: str) -> str:
    """Convert a symbol to the cache key used on disk."""
    return str(ticker).strip().upper().replace(".", "-")


def _utc_now() -> str:
    """Return an ISO-8601 timestamp suitable for progress.json."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class ResilientYFinance:
    """Resumable yfinance downloader with parquet cache and bounded backoff."""

    def __init__(
        self,
        cache_dir: Path | str,
        max_retries: int = 8,
        backoff_base: float = 2.0,
        backoff_cap_sec: float = 1800.0,
        per_host_rate_limit_sec: float = 0.5,
        user_agent: str | None = None,
        jitter: bool = True,
        offline: bool = False,
    ) -> None:
        """Initialise the cache directory and progress tracker.

        With ``offline=True`` every request is served from the cache and the
        network is never used.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.cache_dir / "progress.json"
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap_sec = backoff_cap_sec
        self.per_host_rate_limit_sec = per_host_rate_limit_sec
        self.user_agent = user_agent
        self.jitter = jitter
        self.offline = offline
        self._last_request_monotonic: float | None = None
        self.progress = self._load_progress()
        self._write_progress()

    def download_one(self, ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
        """Download one ticker, preferring cache when the requested range is covered."""
        symbol = _normalise_ticker(ticker)
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        cached = self._read_cache(symbol)

        if self._cache_covers(cached, start_ts, end_ts) or self.offline:
            return self._slice_history(cached, start_ts, end_ts)

        retries = 0
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                self._respect_rate_limit()
                history = self._fetch_history(symbol, start, end, interval)
                if history.empty:
                    LOGGER.info("Empty price history for %s", symbol)
                    self.progress["permanent_failures"][symbol] = "empty dataframe"
                    self.progress["successes"].pop(symbol, None)
                    self._write_progress()
                    return _empty_history()

                prepared = self._prepare_history(history)
                combined = self._merge_histories(cached, prepared)
                self._write_cache(symbol, combined)
                self.progress["successes"][symbol] = _utc_now()
                self.progress["permanent_failures"].pop(symbol, None)
                self._write_progress()
                return self._slice_history(combined, start_ts, end_ts)
            except KeyboardInterrupt:
                self._write_progress()
                raise
            except Exception as exc:  # noqa: BLE001 - boundary catches are the point here.
                last_error = exc
                if self._is_rate_limit_error(exc) and attempt + 1 < self.max_retries:
                    retries += 1
                    self.progress["rate_limit_attempts"][symbol] = retries
                    self._write_progress()
                    time.sleep(self._backoff_delay(attempt))
                    continue

                message = str(exc) or exc.__class__.__name__
                LOGGER.warning("Permanent yfinance failure for %s: %s", symbol, message)
                self.progress["permanent_failures"][symbol] = message
                self.progress["successes"].pop(symbol, None)
                self._write_progress()
                return _empty_history()

        message = str(last_error) if last_error is not None else "unknown failure"
        self.progress["permanent_failures"][symbol] = message
        self.progress["successes"].pop(symbol, None)
        self._write_progress()
        return _empty_history()

    def download_many(
        self,
        tickers: list[str],
        start: str,
        end: str,
        interval: str = "1d",
        resume: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Download a batch of tickers while persisting progress after each symbol."""
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        results: dict[str, pd.DataFrame] = {}

        for ticker in tickers:
            symbol = _normalise_ticker(ticker)
            try:
                if resume and symbol in self.progress["successes"]:
                    results[symbol] = self._slice_history(self._read_cache(symbol), start_ts, end_ts)
                else:
                    results[symbol] = self.download_one(symbol, start, end, interval=interval)
            except KeyboardInterrupt:
                self._write_progress()
                raise
            finally:
                self._write_progress()

        return results

    def _backoff_delay(self, attempt: int) -> float:
        """Compute exponential backoff for the given retry attempt."""
        delay = min(self.backoff_cap_sec, self.backoff_base**attempt)
        if self.jitter:
            delay *= random.uniform(1.0, 1.5)
        return delay

    def _is_rate_limit_error(self, exc: Exception) -> bool:
        """Recognise yfinance and HTTP 429 rate-limit failures."""
        try:
            import yfinance as yf

            rate_limit_error = getattr(getattr(yf, "exceptions", object()), "YFRateLimitError", None)
            if rate_limit_error is not None and isinstance(exc, rate_limit_error):
                return True
        except Exception:  # pragma: no cover - defensive import fallback only.
            pass

        if isinstance(exc, requests.HTTPError) and getattr(getattr(exc, "response", None), "status_code", None) == 429:
            return True

        text = str(exc).lower()
        return "too many requests" in text or "rate limit" in text or "429" in text

    def _default_progress(self) -> dict[str, dict[str, str | int]]:
        """Construct an empty progress payload."""
        return {"successes": {}, "permanent_failures": {}, "rate_limit_attempts": {}}

    def _load_progress(self) -> dict[str, dict[str, str | int]]:
        """Load progress.json if it exists, otherwise create an empty payload."""
        if not self.progress_path.exists():
            return self._default_progress()

        try:
            payload = json.loads(self.progress_path.read_text())
        except json.JSONDecodeError:
            LOGGER.warning("Invalid progress.json at %s, resetting state", self.progress_path)
            return self._default_progress()

        progress = self._default_progress()
        for key in progress:
            value = payload.get(key, {})
            progress[key] = value if isinstance(value, dict) else {}
        return progress

    def _write_progress(self) -> None:
        """Persist progress.json via tempfile plus atomic replace."""
        payload = json.dumps(self.progress, indent=2, sort_keys=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.cache_dir,
            prefix="progress-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            temp_path = Path(handle.name)

        os.replace(temp_path, self.progress_path)

    def _ticker_path(self, ticker: str) -> Path:
        """Resolve the parquet cache path for a ticker."""
        return self.cache_dir / f"{ticker}.parquet"

    def _read_cache(self, ticker: str) -> pd.DataFrame:
        """Load cached parquet history for a ticker when present."""
        path = self._ticker_path(ticker)
        if not path.exists():
            return _empty_history()

        frame = pd.read_parquet(path)
        if not isinstance(frame.index, pd.DatetimeIndex):
            frame.index = pd.to_datetime(frame.index)
        frame.index = frame.index.tz_localize(None) if frame.index.tz is not None else frame.index
        frame.index = frame.index.normalize()
        frame.index.name = "date"
        return frame.sort_index()

    def _write_cache(self, ticker: str, frame: pd.DataFrame) -> None:
        """Write a ticker cache file with a stable column order."""
        prepared = frame.copy().sort_index()
        prepared.index.name = "date"
        prepared = prepared.reindex(columns=REQUIRED_COLUMNS)
        prepared.to_parquet(self._ticker_path(ticker))

    def _cache_covers(self, frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> bool:
        """Check whether cached data spans the full requested date range."""
        if frame.empty:
            return False
        return frame.index.min() <= start and frame.index.max() >= end

    def _slice_history(self, frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return the inclusive date slice for the requested range."""
        if frame.empty:
            return _empty_history()
        sliced = frame.loc[(frame.index >= start) & (frame.index <= end)]
        sliced.index.name = "date"
        return sliced

    def _respect_rate_limit(self) -> None:
        """Delay a request until the per-host spacing requirement is met."""
        now = time.monotonic()
        if self._last_request_monotonic is not None:
            wait_sec = self.per_host_rate_limit_sec - (now - self._last_request_monotonic)
            if wait_sec > 0:
                time.sleep(wait_sec)
        self._last_request_monotonic = time.monotonic()

    def _fetch_history(self, ticker: str, start: str, end: str, interval: str) -> pd.DataFrame:
        """Fetch raw price history from yfinance."""
        import yfinance as yf

        ticker_obj = yf.Ticker(ticker)
        self._apply_user_agent(ticker_obj)
        return ticker_obj.history(start=start, end=end, interval=interval, auto_adjust=False)

    def _apply_user_agent(self, ticker_obj: object) -> None:
        """Best-effort user-agent injection for yfinance internals."""
        if not self.user_agent:
            return

        for attr_name in ("session", "_session"):
            session = getattr(ticker_obj, attr_name, None)
            if hasattr(session, "headers"):
                session.headers.setdefault("User-Agent", self.user_agent)

        data_obj = getattr(ticker_obj, "_data", None)
        data_session = getattr(data_obj, "_session", None)
        if hasattr(data_session, "headers"):
            data_session.headers.setdefault("User-Agent", self.user_agent)

    def _prepare_history(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Normalise yfinance history into the project cache schema."""
        prepared = frame.copy()
        if not isinstance(prepared.index, pd.DatetimeIndex):
            prepared.index = pd.to_datetime(prepared.index)
        prepared.index = prepared.index.tz_localize(None) if prepared.index.tz is not None else prepared.index
        prepared.index = prepared.index.normalize()
        prepared.index.name = "date"
        prepared.columns = [str(column).strip().lower().replace(" ", "_") for column in prepared.columns]

        if "adj_close" not in prepared.columns and "close" in prepared.columns:
            prepared["adj_close"] = prepared["close"]

        prepared = prepared.reindex(columns=REQUIRED_COLUMNS)
        prepared = prepared[~prepared.index.duplicated(keep="last")]
        for column in REQUIRED_COLUMNS:
            if column not in prepared.columns:
                prepared[column] = np.nan
        return prepared.sort_index()

    def _merge_histories(self, cached: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
        """Merge cached and newly fetched data, preferring fresh rows on overlap."""
        if cached.empty:
            return fresh
        combined = pd.concat([cached, fresh], axis=0)
        combined = combined[~combined.index.duplicated(keep="last")]
        combined.index.name = "date"
        return combined.sort_index().reindex(columns=REQUIRED_COLUMNS)


__all__ = ["ResilientYFinance"]
