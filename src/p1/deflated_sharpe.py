from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import kurtosis, norm, skew


def _sharpe_statistics(returns: ArrayLike) -> tuple[float, int, float, float, float]:
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1:
        raise ValueError("returns must be one-dimensional.")
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError("returns must contain at least two finite observations.")

    standard_deviation = float(values.std(ddof=1))
    sharpe = float(values.mean() / standard_deviation) if standard_deviation > 0.0 else 0.0
    skewness = float(skew(values, bias=False)) if len(values) > 2 else 0.0
    kurtosis_raw = float(kurtosis(values, fisher=False, bias=False)) if len(values) > 3 else 3.0
    variance = max(
        1.0 - skewness * sharpe + ((kurtosis_raw - 1.0) / 4.0) * sharpe**2,
        1e-12,
    ) / (len(values) - 1)
    return sharpe, len(values), skewness, kurtosis_raw, float(variance)


def probabilistic_sharpe_ratio(
    returns: ArrayLike,
    sharpe_benchmark: float = 0.0,
) -> float:
    """Probability that a per-period Sharpe exceeds a benchmark."""

    sharpe, n_obs, skewness, kurtosis_raw, _ = _sharpe_statistics(returns)
    denominator = np.sqrt(
        max(
            1.0 - skewness * sharpe + ((kurtosis_raw - 1.0) / 4.0) * sharpe**2,
            1e-12,
        )
    )
    z_score = (sharpe - float(sharpe_benchmark)) * np.sqrt(n_obs - 1) / denominator
    return float(norm.cdf(z_score))


def deflated_sharpe_ratio(
    returns: ArrayLike,
    n_trials: int,
    sharpe_variance: float | None = None,
) -> float:
    """Probability that Sharpe exceeds the expected best of many trials."""

    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    if n_trials <= 1:
        return probabilistic_sharpe_ratio(returns)

    _, _, _, _, sampling_variance = _sharpe_statistics(returns)
    trial_variance = sampling_variance if sharpe_variance is None else float(sharpe_variance)
    if not np.isfinite(trial_variance) or trial_variance < 0.0:
        raise ValueError("sharpe_variance must be finite and non-negative.")
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    euler_gamma = 0.5772156649
    benchmark = np.sqrt(trial_variance) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    return probabilistic_sharpe_ratio(returns, sharpe_benchmark=float(benchmark))


def bonferroni_threshold(alpha: float, n_trials: int) -> float:
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    return float(alpha / n_trials)
