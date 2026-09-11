from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .deflated_sharpe import deflated_sharpe_ratio


BootstrapReport = dict[str, float | int | str | None | list[str] | dict[str, float]]


def bonferroni_threshold(alpha: float, n_tests: int) -> float:
    """Return the Bonferroni significance threshold."""
    if n_tests <= 0:
        raise ValueError("n_tests must be positive.")
    return float(alpha / n_tests)


def _return_frame(returns: pd.DataFrame | pd.Series) -> pd.DataFrame:
    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns.copy()
    if frame.empty:
        return pd.DataFrame(index=frame.index)
    numeric = frame.apply(pd.to_numeric, errors="coerce").sort_index()
    return numeric


def _pvalue_series(pvalues: pd.Series | dict[str, float]) -> pd.Series:
    series = pd.Series(pvalues, dtype=float).sort_index()
    if series.empty:
        return series
    if ((series < 0.0) | (series > 1.0)).any():
        raise ValueError("p-values must lie in [0, 1].")
    return series


def one_sided_mean_pvalues(return_df: pd.DataFrame | pd.Series) -> pd.Series:
    """Compute one-sided p-values for positive mean returns."""
    frame = _return_frame(return_df)
    pvalues: dict[str, float] = {}
    for column in frame.columns:
        sample = frame[column].dropna()
        if len(sample) < 3 or float(sample.std(ddof=1)) == 0.0:
            pvalues[str(column)] = 1.0
            continue
        t_stat, two_sided = stats.ttest_1samp(sample, popmean=0.0, nan_policy="omit")
        if np.isnan(t_stat) or np.isnan(two_sided):
            pvalues[str(column)] = 1.0
        elif t_stat > 0.0:
            pvalues[str(column)] = float(two_sided / 2.0)
        else:
            pvalues[str(column)] = float(1.0 - two_sided / 2.0)
    return pd.Series(pvalues, dtype=float).sort_index()


def bonferroni_correction(pvalues: pd.Series | dict[str, float]) -> pd.Series:
    """Adjust p-values with the Bonferroni correction."""
    series = _pvalue_series(pvalues)
    adjusted = np.minimum(series.to_numpy(dtype=float) * max(len(series), 1), 1.0)
    return pd.Series(adjusted, index=series.index, name="bonferroni_p")


def holm_bonferroni(pvalues: pd.Series | dict[str, float]) -> pd.Series:
    """Adjust p-values with the Holm step-down procedure."""
    series = _pvalue_series(pvalues)
    if series.empty:
        return pd.Series(dtype=float, name="holm_p")

    ordered = series.sort_values()
    adjusted = pd.Series(index=ordered.index, dtype=float)
    running_max = 0.0
    m = len(ordered)
    for rank, (name, value) in enumerate(ordered.items(), start=1):
        candidate = min((m - rank + 1) * float(value), 1.0)
        running_max = max(running_max, candidate)
        adjusted.loc[name] = running_max
    return adjusted.reindex(series.index).rename("holm_p")


def benjamini_hochberg(pvalues: pd.Series | dict[str, float]) -> pd.Series:
    """Adjust p-values with the Benjamini-Hochberg FDR procedure."""
    series = _pvalue_series(pvalues)
    if series.empty:
        return pd.Series(dtype=float, name="bh_adjusted_p")

    ordered = series.sort_values()
    m = len(ordered)
    raw = pd.Series(
        [min(float(value) * m / rank, 1.0) for rank, value in enumerate(ordered.to_numpy(dtype=float), start=1)],
        index=ordered.index,
        dtype=float,
    )
    adjusted = raw.iloc[::-1].cummin().iloc[::-1]
    return adjusted.reindex(series.index).rename("bh_adjusted_p")


def benjamini_yekutieli(pvalues: pd.Series | dict[str, float]) -> pd.Series:
    """Adjust p-values with the dependency-robust Benjamini-Yekutieli procedure."""
    series = _pvalue_series(pvalues)
    if series.empty:
        return pd.Series(dtype=float, name="by_adjusted_p")

    harmonic = sum(1.0 / idx for idx in range(1, len(series) + 1))
    ordered = series.sort_values()
    raw = pd.Series(
        [
            min(float(value) * len(ordered) * harmonic / rank, 1.0)
            for rank, value in enumerate(ordered.to_numpy(dtype=float), start=1)
        ],
        index=ordered.index,
        dtype=float,
    )
    adjusted = raw.iloc[::-1].cummin().iloc[::-1]
    return adjusted.reindex(series.index).rename("by_adjusted_p")


def _stationary_bootstrap_indices(length: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    if length <= 0:
        return np.array([], dtype=int)
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    restart_probability = 1.0 / float(block_size)
    indices = np.empty(length, dtype=int)
    indices[0] = int(rng.integers(0, length))
    for step in range(1, length):
        if float(rng.random()) < restart_probability:
            indices[step] = int(rng.integers(0, length))
        else:
            indices[step] = (indices[step - 1] + 1) % length
    return indices


def _studentized_tstats(returns: np.ndarray, *, positive_only: bool = False) -> np.ndarray:
    sample = np.asarray(returns, dtype=float)
    if sample.ndim != 2 or sample.size == 0:
        return np.zeros(sample.shape[1] if sample.ndim == 2 else 0, dtype=float)

    means = sample.mean(axis=0)
    std = sample.std(axis=0, ddof=1)
    valid = std > 1e-12
    tstats = np.zeros(sample.shape[1], dtype=float)
    scaled_means = np.maximum(means, 0.0) if positive_only else means
    tstats[valid] = np.sqrt(sample.shape[0]) * scaled_means[valid] / std[valid]
    return tstats


def _default_block_size(length: int, requested: int | None = None) -> int:
    if requested is not None:
        return max(1, min(int(requested), max(length, 1)))
    if length <= 1:
        return 1
    return max(2, min(int(math.sqrt(length)), length))


def white_reality_check(
    return_df: pd.DataFrame | pd.Series,
    *,
    n_bootstrap: int,
    block_size: int | None = None,
    random_seed: int = 0,
) -> BootstrapReport:
    """Run White's Reality Check with stationary bootstrap."""
    frame = _return_frame(return_df).fillna(0.0)
    length = len(frame)
    effective_block = _default_block_size(length, block_size)
    if frame.empty:
        return {
            "pvalue": 1.0,
            "best_strategy": None,
            "observed_max_t": 0.0,
            "block_size": effective_block,
            "candidate_pvalues": {},
        }

    returns = frame.to_numpy(dtype=float)
    observed_t = _studentized_tstats(returns)
    means = returns.mean(axis=0)
    best_idx = int(np.argmax(observed_t))
    centered = returns - means
    rng = np.random.default_rng(random_seed)
    boot_max = np.empty(max(n_bootstrap, 1), dtype=float)
    for draw in range(len(boot_max)):
        idx = _stationary_bootstrap_indices(length, effective_block, rng)
        sample = centered[idx]
        boot_max[draw] = float(np.nanmax(_studentized_tstats(sample)))

    candidate_pvalues = {
        str(column): float(np.mean(boot_max >= observed_t[idx]))
        for idx, column in enumerate(frame.columns)
    }
    return {
        "pvalue": float(np.mean(boot_max >= observed_t[best_idx])),
        "best_strategy": str(frame.columns[best_idx]),
        "observed_max_t": float(observed_t[best_idx]),
        "block_size": effective_block,
        "candidate_pvalues": candidate_pvalues,
    }


def hansen_spa_test(
    return_df: pd.DataFrame | pd.Series,
    *,
    n_bootstrap: int,
    block_size: int | None = None,
    alpha: float = 0.05,
    random_seed: int = 0,
) -> BootstrapReport:
    """Run Hansen's SPA test with stationary bootstrap."""
    frame = _return_frame(return_df).fillna(0.0)
    length = len(frame)
    effective_block = _default_block_size(length, block_size)
    if frame.empty:
        return {
            "pvalue": 1.0,
            "threshold": 0.0,
            "survivors": [],
            "block_size": effective_block,
            "candidate_pvalues": {},
        }

    returns = frame.to_numpy(dtype=float)
    observed_t = _studentized_tstats(returns, positive_only=True)
    centered = returns - np.maximum(returns.mean(axis=0), 0.0)
    rng = np.random.default_rng(random_seed)
    boot_max = np.empty(max(n_bootstrap, 1), dtype=float)
    for draw in range(len(boot_max)):
        idx = _stationary_bootstrap_indices(length, effective_block, rng)
        sample = centered[idx]
        boot_max[draw] = float(np.nanmax(_studentized_tstats(sample, positive_only=True)))

    candidate_pvalues = {
        str(column): float(np.mean(boot_max >= observed_t[idx]))
        for idx, column in enumerate(frame.columns)
    }
    threshold = float(np.quantile(boot_max, 1.0 - alpha))
    survivors = [str(column) for column, pvalue in candidate_pvalues.items() if pvalue <= alpha]
    return {
        "pvalue": float(np.mean(boot_max >= np.nanmax(observed_t))),
        "threshold": threshold,
        "survivors": survivors,
        "block_size": effective_block,
        "candidate_pvalues": candidate_pvalues,
    }


def deflated_sharpe_multivariate(returns_matrix: pd.DataFrame | np.ndarray) -> pd.Series:
    """Compute deflated Sharpe ratios across multiple candidate return streams."""
    if isinstance(returns_matrix, pd.DataFrame):
        frame = _return_frame(returns_matrix)
    else:
        array = np.asarray(returns_matrix, dtype=float)
        if array.ndim != 2:
            raise ValueError("returns_matrix must be two-dimensional.")
        columns = [f"factor_{idx}" for idx in range(array.shape[1])]
        frame = pd.DataFrame(array, columns=columns)

    if frame.empty:
        return pd.Series(dtype=float, name="deflated_sharpe")

    scores: dict[str, float] = {}
    n_trials = max(frame.shape[1], 1)
    trial_sharpes = frame.apply(lambda sample: sample.mean() / sample.std(ddof=1))
    sharpe_variance = float(trial_sharpes.var(ddof=1)) if n_trials > 1 else 0.0
    for column in frame.columns:
        sample = frame[column].dropna()
        if len(sample) < 3 or float(sample.std(ddof=1)) == 0.0:
            scores[str(column)] = 0.0
            continue
        scores[str(column)] = float(
            deflated_sharpe_ratio(
                returns=sample,
                n_trials=n_trials,
                sharpe_variance=sharpe_variance,
            )
        )
    return pd.Series(scores, dtype=float).sort_index().rename("deflated_sharpe")


def _one_sided_tstats(return_df: pd.DataFrame) -> pd.Series:
    tstats: dict[str, float] = {}
    for column in return_df.columns:
        sample = return_df[column].dropna()
        if len(sample) < 3 or float(sample.std(ddof=1)) == 0.0:
            tstats[str(column)] = 0.0
        else:
            tstats[str(column)] = float(np.sqrt(len(sample)) * sample.mean() / sample.std(ddof=1))
    return pd.Series(tstats, dtype=float).sort_index()


def _benchmark_series(benchmark: pd.Series | pd.DataFrame | None) -> pd.Series | None:
    if benchmark is None:
        return None
    if isinstance(benchmark, pd.DataFrame):
        if benchmark.shape[1] == 0:
            return None
        if benchmark.shape[1] == 1:
            series = benchmark.iloc[:, 0]
        else:
            series = benchmark.mean(axis=1)
    else:
        series = benchmark
    return pd.Series(series, dtype=float).sort_index()


def screen_factor_zoo(
    factor_returns_df: pd.DataFrame,
    benchmark: pd.Series | pd.DataFrame | None = None,
    n_bootstrap: int = 1000,
    fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    """Screen factor returns with multiple-testing corrections."""
    frame = _return_frame(factor_returns_df)
    benchmark_series = _benchmark_series(benchmark)
    if benchmark_series is not None and not frame.empty:
        frame = frame.sub(benchmark_series, axis=0)

    columns = [
        "t_stat",
        "raw_p",
        "bonferroni_p",
        "holm_p",
        "white_rc_p",
        "spa_p",
        "bh_adjusted_p",
        "survives_005",
        "survives_fdr",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns, dtype=float)

    raw_p = one_sided_mean_pvalues(frame)
    t_stat = _one_sided_tstats(frame).reindex(raw_p.index)
    bonferroni_p = bonferroni_correction(raw_p)
    holm_p = holm_bonferroni(raw_p)
    bh_adjusted_p = benjamini_hochberg(raw_p)
    white_report = white_reality_check(frame, n_bootstrap=max(n_bootstrap, 1))
    spa_report = hansen_spa_test(frame, n_bootstrap=max(n_bootstrap, 1), alpha=fdr_alpha)

    result = pd.DataFrame(
        {
            "t_stat": t_stat,
            "raw_p": raw_p,
            "bonferroni_p": bonferroni_p,
            "holm_p": holm_p,
            "white_rc_p": pd.Series(white_report["candidate_pvalues"], dtype=float),
            "spa_p": pd.Series(spa_report["candidate_pvalues"], dtype=float),
            "bh_adjusted_p": bh_adjusted_p,
        }
    ).reindex(raw_p.index)
    result["survives_005"] = result["holm_p"] <= 0.05
    result["survives_fdr"] = result["bh_adjusted_p"] <= fdr_alpha
    return result[columns]
