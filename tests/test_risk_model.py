from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p1.risk_model import BARRAStyleRiskModel, construct_sector_neutral_portfolio


def _synthetic_panel(n_dates: int = 32) -> tuple[pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    tickers = ["AAA", "AAB", "BBB", "BBC", "CCC", "CCD"]
    sectors = {
        "AAA": "Tech",
        "AAB": "Tech",
        "BBB": "Financials",
        "BBC": "Financials",
        "CCC": "Industrials",
        "CCD": "Industrials",
    }

    exposure_rows: list[dict[str, object]] = []
    return_rows: list[dict[str, object]] = []
    for date_idx, date in enumerate(dates):
        market_shock = rng.normal(0.0, 0.002)
        for ticker_idx, ticker in enumerate(tickers):
            size = -1.5 + 0.55 * ticker_idx + 0.02 * date_idx
            beta = 0.8 + 0.05 * ticker_idx
            volatility = 0.15 + 0.01 * (ticker_idx % 3) + 0.002 * np.cos(date_idx / 5.0)
            momentum = np.sin(date_idx / 4.0 + ticker_idx / 3.0)
            sector_alpha = {"Tech": 0.0015, "Financials": 0.0004, "Industrials": -0.0002}[sectors[ticker]]
            noise = rng.normal(0.0, 0.0015)
            realized = 0.0012 * size - 0.0010 * volatility + 0.0018 * momentum + sector_alpha + market_shock + noise

            exposure_rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "sector": sectors[ticker],
                    "size": size,
                    "beta": beta,
                    "volatility": volatility,
                    "momentum": momentum,
                }
            )
            return_rows.append({"date": date, "ticker": ticker, "return": realized})

    exposures = pd.DataFrame(exposure_rows).set_index(["date", "ticker"]).sort_index()
    returns = pd.DataFrame(return_rows).set_index(["date", "ticker"]).sort_index()["return"]
    return returns, exposures


def test_fit_produces_factor_return_history() -> None:
    returns, exposures = _synthetic_panel()
    model = BARRAStyleRiskModel()

    model.fit(returns, exposures)
    factor_returns = model.factor_returns()

    assert not factor_returns.empty
    assert {"size", "beta", "volatility", "momentum"}.issubset(factor_returns.columns)
    assert any(column.startswith("sector_") for column in factor_returns.columns)


def test_predict_covariance_is_psd() -> None:
    returns, exposures = _synthetic_panel()
    model = BARRAStyleRiskModel()
    model.fit(returns, exposures)

    latest_date = exposures.index.get_level_values("date").max()
    covariance = model.predict_covariance(exposures.xs(latest_date, level="date"))
    eigenvalues = np.linalg.eigvalsh(covariance)

    assert covariance.shape == (6, 6)
    assert float(eigenvalues.min()) >= -1e-8


def test_residual_covariance_is_diagonal_and_non_negative() -> None:
    returns, exposures = _synthetic_panel()
    model = BARRAStyleRiskModel()
    model.fit(returns, exposures)

    residual_cov = model.residual_covariance()

    assert residual_cov.shape == (6, 6)
    assert np.allclose(residual_cov, np.diag(np.diag(residual_cov)))
    assert np.all(np.diag(residual_cov) >= 0.0)


def test_fit_handles_empty_input() -> None:
    empty_returns = pd.Series(dtype=float, name="return")
    empty_exposures = pd.DataFrame(columns=["sector", "size", "beta", "volatility", "momentum"])
    model = BARRAStyleRiskModel()

    model.fit(empty_returns, empty_exposures)

    assert model.factor_returns().empty
    assert model.residual_covariance().shape == (0, 0)


def test_fit_drops_nan_rows_and_still_builds_covariance() -> None:
    returns, exposures = _synthetic_panel()
    corrupted_returns = returns.copy()
    corrupted_exposures = exposures.copy()
    corrupted_returns.iloc[0] = np.nan
    corrupted_exposures.iloc[1, corrupted_exposures.columns.get_loc("momentum")] = np.nan

    model = BARRAStyleRiskModel()
    model.fit(corrupted_returns, corrupted_exposures)
    latest_date = exposures.index.get_level_values("date").max()
    covariance = model.predict_covariance(exposures.xs(latest_date, level="date"))

    assert not model.factor_returns().empty
    assert covariance.shape == (6, 6)
    assert np.isfinite(covariance).all()


def test_historical_risk_estimates_ignore_future_returns() -> None:
    returns, exposures = _synthetic_panel(n_dates=40)
    cutoff = exposures.index.get_level_values("date").unique()[24]
    perturbed_returns = returns.copy()
    future = perturbed_returns.index.get_level_values("date") > cutoff
    perturbed_returns.loc[future] = perturbed_returns.loc[future] + 0.50

    original = BARRAStyleRiskModel()
    original.fit(returns, exposures)
    perturbed = BARRAStyleRiskModel()
    perturbed.fit(perturbed_returns, exposures)

    tickers = exposures.xs(cutoff, level="date").index
    assert np.allclose(original.factor_covariance(as_of=cutoff), perturbed.factor_covariance(as_of=cutoff))
    assert np.allclose(
        original.specific_variance(tickers, as_of=cutoff),
        perturbed.specific_variance(tickers, as_of=cutoff),
    )


def test_sector_neutral_portfolio_satisfies_constraints() -> None:
    returns, exposures = _synthetic_panel()
    model = BARRAStyleRiskModel()
    model.fit(returns, exposures)

    latest_date = exposures.index.get_level_values("date").max()
    cross_section = exposures.xs(latest_date, level="date")
    alpha = pd.Series(
        {"AAA": 0.06, "AAB": -0.02, "BBB": 0.05, "BBC": -0.03, "CCC": 0.04, "CCD": -0.01},
        name="alpha",
    )
    weights = construct_sector_neutral_portfolio(alpha, model, cross_section["sector"], weight_cap=0.2)

    sector_sums = weights.groupby(cross_section.loc[weights.index, "sector"]).sum()

    assert weights.index.tolist() == alpha.index.tolist()
    assert float(np.abs(weights).sum()) <= 1.0 + 1e-6
    assert float(np.abs(weights).max()) <= 0.2 + 1e-6
    assert np.allclose(sector_sums.to_numpy(dtype=float), 0.0, atol=1e-6)
    assert weights["AAA"] > weights["AAB"]
    assert weights["BBB"] > weights["BBC"]
