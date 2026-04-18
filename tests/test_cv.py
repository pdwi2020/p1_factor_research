from __future__ import annotations

import pandas as pd

from p1.cv import PurgedWalkForwardCV


def _sample_frame():
    dates = pd.date_range("2021-01-01", periods=30, freq="W-FRI")
    return pd.DataFrame({"x": range(len(dates))}, index=dates)


def test_purge_embargo():
    X = _sample_frame()
    cv = PurgedWalkForwardCV(n_splits=4, embargo_weeks=2)
    for train_idx, test_idx in cv.split(X):
        assert set(train_idx).isdisjoint(set(test_idx))


def test_embargo_respects_weeks():
    X = _sample_frame()
    cv = PurgedWalkForwardCV(n_splits=4, embargo_weeks=2)
    for train_idx, test_idx in cv.split(X):
        train_dates = X.index[train_idx]
        test_dates = X.index[test_idx]
        if len(train_dates) and len(test_dates):
            assert train_dates.max() <= test_dates.min() - pd.Timedelta(weeks=2)


def test_n_splits():
    X = _sample_frame()
    cv = PurgedWalkForwardCV(n_splits=4, embargo_weeks=2)
    assert len(list(cv.split(X))) == 4


def test_index_disjoint():
    X = _sample_frame()
    cv = PurgedWalkForwardCV(n_splits=4, embargo_weeks=2)
    seen_test = set()
    for _, test_idx in cv.split(X):
        overlap = seen_test.intersection(set(test_idx))
        assert not overlap
        seen_test.update(test_idx)
