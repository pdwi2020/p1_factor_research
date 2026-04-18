from __future__ import annotations

import numpy as np
from scipy.stats import norm


def probabilistic_sharpe_ratio(
    sharpe: float,
    sharpe_benchmark: float,
    n_obs: int,
    skewness: float,
    kurtosis: float,
) -> float:
    effective_n = max(int(n_obs) - 1, 1)
    denominator = np.sqrt(max(1.0 - skewness * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe**2, 1e-12))
    z_score = (sharpe - sharpe_benchmark) * np.sqrt(effective_n) / denominator
    return float(norm.cdf(z_score))


def deflated_sharpe_ratio(
    sharpe: float,
    n_trials: int,
    n_obs: int,
    skewness: float,
    kurtosis: float,
) -> float:
    if n_trials <= 1:
        return probabilistic_sharpe_ratio(sharpe, 0.0, n_obs, skewness, kurtosis)

    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    euler_gamma = 0.5772156649
    sr_std = np.sqrt(max(1.0 - skewness * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe**2, 1e-12) / max(n_obs - 1, 1))
    benchmark = sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    return probabilistic_sharpe_ratio(sharpe, benchmark, n_obs, skewness, kurtosis)


def bonferroni_threshold(alpha: float, n_trials: int) -> float:
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    return float(alpha / n_trials)
