from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from p1.deflated_sharpe import deflated_sharpe_ratio, probabilistic_sharpe_ratio


def test_probabilistic_sharpe_matches_normal_return_approximation() -> None:
    rng = np.random.default_rng(17)
    returns = rng.normal(0.0002, 0.01, size=4_000)
    per_period_sharpe = returns.mean() / returns.std(ddof=1)
    normal_approximation = norm.cdf(per_period_sharpe * np.sqrt(len(returns) - 1))

    assert probabilistic_sharpe_ratio(returns) == pytest.approx(normal_approximation, abs=0.01)


def test_deflated_sharpe_decreases_with_trial_count() -> None:
    rng = np.random.default_rng(29)
    returns = rng.normal(0.001, 0.01, size=1_000)

    scores = [
        deflated_sharpe_ratio(returns, n_trials=n_trials, sharpe_variance=0.0025)
        for n_trials in (2, 8, 64)
    ]

    assert scores[0] > scores[1] > scores[2]


def test_annualized_sharpe_call_pattern_is_rejected() -> None:
    with pytest.raises(TypeError):
        deflated_sharpe_ratio(
            sharpe=1.0,
            n_trials=1,
            n_obs=252,
            skewness=0.0,
            kurtosis=3.0,
        )
