from __future__ import annotations

from collections.abc import Generator

import numpy as np
import pandas as pd


class PurgedWalkForwardCV:
    def __init__(self, n_splits: int = 5, embargo_weeks: int = 2) -> None:
        self.n_splits = n_splits
        self.embargo_weeks = embargo_weeks

    def split(self, X: pd.DataFrame) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        dates = self._extract_dates(X.index)
        unique_dates = pd.Index(sorted(pd.unique(dates)))
        if len(unique_dates) <= self.n_splits:
            raise ValueError("Not enough unique dates for the requested number of splits.")

        test_blocks = [block for block in np.array_split(unique_dates, self.n_splits + 1)[1:] if len(block) > 0]
        embargo_delta = pd.Timedelta(weeks=self.embargo_weeks)

        for block in test_blocks:
            test_dates = pd.Index(block)
            test_start = test_dates.min()
            train_mask = dates < (test_start - embargo_delta)
            test_mask = dates.isin(test_dates)
            yield np.flatnonzero(train_mask), np.flatnonzero(test_mask)

    @staticmethod
    def _extract_dates(index: pd.Index) -> pd.DatetimeIndex:
        if isinstance(index, pd.MultiIndex):
            return pd.to_datetime(index.get_level_values("date"))
        return pd.to_datetime(index)


def evaluate_cv(signals_df: pd.DataFrame, returns_df: pd.DataFrame, strategy_fn, cv: PurgedWalkForwardCV) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(signals_df), start=1):
        train_signals = signals_df.iloc[train_idx]
        train_returns = returns_df.iloc[train_idx]
        test_signals = signals_df.iloc[test_idx]
        test_returns = returns_df.iloc[test_idx]

        try:
            result = strategy_fn(train_signals, train_returns, test_signals, test_returns)
        except TypeError:
            result = strategy_fn(test_signals, test_returns)

        record = {"fold": fold, "train_size": int(len(train_idx)), "test_size": int(len(test_idx))}
        if isinstance(result, dict):
            record.update(result)
        elif np.isscalar(result):
            record["score"] = float(result)
        else:
            record["score"] = result
        records.append(record)

    return pd.DataFrame(records)
