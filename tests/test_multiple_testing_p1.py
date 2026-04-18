from __future__ import annotations

import numpy as np
import pandas as pd

from p1.multiple_testing import (
    benjamini_hochberg,
    benjamini_yekutieli,
    bonferroni_correction,
    bonferroni_threshold,
    deflated_sharpe_multivariate,
    hansen_spa_test,
    holm_bonferroni,
    screen_factor_zoo,
    white_reality_check,
)


def _factor_returns(seed: int = 31, n_obs: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "winner": 0.0035 + rng.normal(scale=0.0012, size=n_obs),
            "runner_up": 0.0015 + rng.normal(scale=0.0015, size=n_obs),
            "flat": rng.normal(scale=0.0015, size=n_obs),
            "loser": -0.0015 + rng.normal(scale=0.0015, size=n_obs),
        },
        index=pd.bdate_range("2021-01-01", periods=n_obs),
    )


def test_bonferroni_threshold_is_alpha_over_tests() -> None:
    assert bonferroni_threshold(0.05, 10) == 0.005


def test_pvalue_adjustments_preserve_expected_ordering() -> None:
    raw = pd.Series({"a": 0.001, "b": 0.01, "c": 0.03, "d": 0.2})

    bonf = bonferroni_correction(raw)
    holm = holm_bonferroni(raw)
    bh = benjamini_hochberg(raw)
    by = benjamini_yekutieli(raw)

    assert (bonf >= raw).all()
    assert (holm >= raw).all()
    assert (bh >= raw).all()
    assert (by >= bh).all()
    assert holm["a"] <= bonf["a"]


def test_white_reality_check_rejects_strong_signal() -> None:
    returns = _factor_returns()
    report = white_reality_check(returns, n_bootstrap=300, block_size=8, random_seed=11)

    assert report["best_strategy"] == "winner"
    assert float(report["pvalue"]) < 0.05
    assert float(report["candidate_pvalues"]["winner"]) < 0.05


def test_hansen_spa_identifies_survivors() -> None:
    returns = _factor_returns()
    report = hansen_spa_test(returns, n_bootstrap=300, block_size=8, alpha=0.05, random_seed=11)

    assert "winner" in report["survivors"]
    assert float(report["candidate_pvalues"]["winner"]) <= 0.05
    assert 0.0 <= float(report["pvalue"]) <= 1.0


def test_deflated_sharpe_multivariate_scores_winner_highest() -> None:
    returns = _factor_returns()
    scores = deflated_sharpe_multivariate(returns)

    assert scores["winner"] > scores["flat"]
    assert ((scores >= 0.0) & (scores <= 1.0)).all()


def test_screen_factor_zoo_returns_expected_columns_and_flags() -> None:
    returns = _factor_returns()
    benchmark = pd.Series(0.0002, index=returns.index)

    screened = screen_factor_zoo(returns, benchmark=benchmark, n_bootstrap=250, fdr_alpha=0.05)

    assert screened.columns.tolist() == [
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
    assert bool(screened.loc["winner", "survives_fdr"])
    assert bool(screened.loc["winner", "survives_005"])
    assert not bool(screened.loc["loser", "survives_fdr"])


def test_screen_factor_zoo_handles_empty_input() -> None:
    screened = screen_factor_zoo(pd.DataFrame(), n_bootstrap=10)

    assert screened.empty
    assert "raw_p" in screened.columns
