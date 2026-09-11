from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import LinearConstraint, minimize
from sklearn.covariance import LedoitWolf


STYLE_COLUMNS = ("size", "beta", "volatility", "momentum")
SECTOR_COLUMNS = ("sector", "gics_sector", "gics")


def _panel_series(data: pd.DataFrame | pd.Series, name: str) -> pd.Series:
    if isinstance(data, pd.DataFrame):
        if name in data.columns:
            series = data[name]
        elif data.shape[1] == 1:
            series = data.iloc[:, 0]
        else:
            raise ValueError(f"Expected a Series or single-column DataFrame for '{name}'.")
    else:
        series = data

    if not isinstance(series.index, pd.MultiIndex):
        if series.empty:
            empty_index = pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"])
            return pd.Series([], index=empty_index, dtype=float, name=name)
        if {"date", "ticker"}.issubset(series.index.names):
            series.index = series.index.set_names(["date", "ticker"])
        else:
            raise ValueError("Expected a MultiIndex indexed by ['date', 'ticker'].")

    series.index = series.index.set_names(["date", "ticker"])
    return pd.Series(series, dtype=float).sort_index().rename(name)


def _panel_frame(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()
    if not isinstance(frame.index, pd.MultiIndex):
        if frame.empty:
            frame.index = pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"])
            return frame
        if {"date", "ticker"}.issubset(frame.columns):
            frame = frame.set_index(["date", "ticker"])
        else:
            raise ValueError("Expected a MultiIndex on ['date', 'ticker'] or explicit date/ticker columns.")
    frame.index = frame.index.set_names(["date", "ticker"])
    return frame.sort_index()


def _zscore(group: pd.Series) -> pd.Series:
    clean = pd.to_numeric(group, errors="coerce")
    std = float(clean.std(ddof=0))
    if std <= 1e-12 or np.isnan(std):
        return pd.Series(0.0, index=group.index, dtype=float)
    return ((clean - float(clean.mean())) / std).astype(float)


def _sector_column(frame: pd.DataFrame) -> str | None:
    for candidate in SECTOR_COLUMNS:
        if candidate in frame.columns:
            return candidate
    return None


def _prepare_exposure_panel(exposures: pd.DataFrame, factor_columns: list[str] | None = None) -> pd.DataFrame:
    frame = _panel_frame(exposures)
    sector_col = _sector_column(frame)
    dummy_cols = [column for column in frame.columns if column.startswith("sector_")]

    parts: list[pd.DataFrame] = []
    if sector_col is not None:
        sector_dummies = pd.get_dummies(frame[sector_col].fillna("Unknown").astype(str), prefix="sector", dtype=float)
        parts.append(sector_dummies)
    elif dummy_cols:
        parts.append(frame[dummy_cols].astype(float))

    numeric = frame.select_dtypes(include=[np.number]).copy()
    numeric = numeric.drop(columns=dummy_cols, errors="ignore")
    style_cols = [column for column in STYLE_COLUMNS if column in numeric.columns]
    other_numeric = [column for column in numeric.columns if column not in style_cols]
    ordered_numeric = style_cols + other_numeric
    if ordered_numeric:
        standardized = numeric[ordered_numeric].groupby(level="date", group_keys=False).transform(_zscore)
        parts.append(standardized.astype(float))

    design = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=frame.index)
    design = design.replace([np.inf, -np.inf], np.nan)

    if factor_columns is None:
        factor_columns = sorted(design.columns.tolist())
    return design.reindex(columns=factor_columns, fill_value=0.0).sort_index()


def prepare_cross_section(exposures: pd.DataFrame, factor_columns: list[str]) -> pd.DataFrame:
    if isinstance(exposures.index, pd.MultiIndex):
        frame = _panel_frame(exposures)
        unique_dates = pd.Index(frame.index.get_level_values("date").unique())
        if len(unique_dates) != 1:
            raise ValueError("predict_covariance expects exposures for a single date.")
        cross_section = frame.droplevel("date")
    else:
        cross_section = exposures.copy()
        cross_section.index = cross_section.index.astype(str)

    cross_section.index.name = "ticker"
    sector_col = _sector_column(cross_section)
    dummy_cols = [column for column in cross_section.columns if column.startswith("sector_")]

    parts: list[pd.DataFrame] = []
    if sector_col is not None:
        sector_dummies = pd.get_dummies(
            cross_section[sector_col].fillna("Unknown").astype(str),
            prefix="sector",
            dtype=float,
        )
        sector_dummies.index = cross_section.index
        parts.append(sector_dummies)
    elif dummy_cols:
        parts.append(cross_section[dummy_cols].astype(float))

    numeric = cross_section.select_dtypes(include=[np.number]).copy()
    numeric = numeric.drop(columns=dummy_cols, errors="ignore")
    style_cols = [column for column in STYLE_COLUMNS if column in numeric.columns]
    other_numeric = [column for column in numeric.columns if column not in style_cols]
    ordered_numeric = style_cols + other_numeric
    if ordered_numeric:
        standardized = numeric[ordered_numeric].apply(_zscore, axis=0)
        standardized.index = cross_section.index
        parts.append(standardized.astype(float))

    design = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=cross_section.index)
    design = design.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    design.index.name = "ticker"
    return design.reindex(columns=factor_columns, fill_value=0.0).sort_index()


def _cross_section_series(data: pd.Series, name: str) -> pd.Series:
    if isinstance(data.index, pd.MultiIndex):
        series = pd.Series(data)
        series.index = series.index.set_names(["date", "ticker"])
        unique_dates = pd.Index(series.index.get_level_values("date").unique())
        if len(unique_dates) != 1:
            raise ValueError(f"{name} must correspond to a single date.")
        series = series.droplevel("date")
    else:
        series = pd.Series(data)

    series.index = series.index.astype(str)
    series.index.name = "ticker"
    return pd.Series(series, dtype=float if name == "alpha" else object).sort_index().rename(name)


@dataclass
class _FitState:
    factor_columns: list[str]
    factor_returns: pd.DataFrame
    factor_covariance: NDArray[np.float64]
    specific_variance: pd.Series
    specific_variance_history: pd.DataFrame
    asset_order: pd.Index
    latest_raw_exposures: pd.DataFrame


class BARRAStyleRiskModel:
    """Compact BARRA-style factor risk model."""

    def __init__(self) -> None:
        self._state: _FitState | None = None

    def fit(self, returns: pd.DataFrame | pd.Series, exposures: pd.DataFrame) -> None:
        return_series = _panel_series(returns, "return")
        exposure_frame = _panel_frame(exposures)
        if return_series.empty or exposure_frame.empty:
            self._state = _FitState(
                factor_columns=[],
                factor_returns=pd.DataFrame(),
                factor_covariance=np.zeros((0, 0), dtype=float),
                specific_variance=pd.Series(dtype=float),
                specific_variance_history=pd.DataFrame(),
                asset_order=pd.Index([], dtype=object, name="ticker"),
                latest_raw_exposures=pd.DataFrame(),
            )
            return

        design_panel = _prepare_exposure_panel(exposure_frame)
        aligned = design_panel.join(return_series, how="inner").sort_index()
        factor_columns = design_panel.columns.tolist()

        factor_rows: list[pd.Series] = []
        residual_rows: list[pd.Series] = []
        latest_date: pd.Timestamp | None = None

        for date, group in aligned.groupby(level="date"):
            clean = group.replace([np.inf, -np.inf], np.nan).dropna(subset=["return"])
            if clean.empty:
                continue

            x = clean[factor_columns].fillna(0.0).to_numpy(dtype=float)
            y = clean["return"].to_numpy(dtype=float)
            beta = np.linalg.pinv(x) @ y if x.size else np.zeros(len(factor_columns), dtype=float)
            fitted = x @ beta
            residual = y - fitted

            factor_rows.append(pd.Series(beta, index=factor_columns, name=pd.Timestamp(date)))
            residual_index = pd.MultiIndex.from_arrays(
                [[pd.Timestamp(date)] * len(clean), clean.index.get_level_values("ticker")],
                names=["date", "ticker"],
            )
            residual_rows.append(pd.Series(residual, index=residual_index, name="residual"))
            latest_date = pd.Timestamp(date)

        factor_return_frame = pd.DataFrame(factor_rows).sort_index()
        if factor_return_frame.empty or factor_return_frame.shape[1] == 0:
            factor_covariance = np.zeros((len(factor_columns), len(factor_columns)), dtype=float)
        elif len(factor_return_frame) == 1:
            values = factor_return_frame.iloc[0].to_numpy(dtype=float)
            factor_covariance = np.outer(values, values)
        else:
            factor_covariance = LedoitWolf().fit(factor_return_frame.to_numpy(dtype=float)).covariance_

        specific_variance_history = pd.DataFrame()
        if residual_rows:
            residual_series = pd.concat(residual_rows).sort_index()
            residual_wide = residual_series.unstack("ticker").sort_index()
            variance = residual_wide.expanding(min_periods=2).var(ddof=1)
            mean_square = residual_wide.pow(2).expanding(min_periods=1).mean()
            specific_variance_history = variance.fillna(mean_square).fillna(0.0).clip(lower=0.0)
            specific_variance = specific_variance_history.iloc[-1]
        else:
            specific_variance = pd.Series(dtype=float)

        latest_raw = pd.DataFrame()
        asset_order = pd.Index([], dtype=object, name="ticker")
        if latest_date is not None:
            latest_raw = exposure_frame.xs(latest_date, level="date").copy()
            latest_raw.index = latest_raw.index.astype(str)
            latest_raw.index.name = "ticker"
            asset_order = latest_raw.index

        self._state = _FitState(
            factor_columns=factor_columns,
            factor_returns=factor_return_frame,
            factor_covariance=np.asarray(factor_covariance, dtype=float),
            specific_variance=specific_variance.sort_index(),
            specific_variance_history=specific_variance_history,
            asset_order=asset_order,
            latest_raw_exposures=latest_raw.sort_index(),
        )

    def predict_covariance(self, exposures: pd.DataFrame) -> NDArray[np.float64]:
        if self._state is None:
            raise ValueError("Risk model must be fit before calling predict_covariance.")

        if not self._state.factor_columns:
            size = len(exposures.index)
            return np.zeros((size, size), dtype=float)

        design = prepare_cross_section(exposures, self._state.factor_columns)
        specific = self.specific_variance(design.index)
        covariance = design.to_numpy(dtype=float) @ self._state.factor_covariance @ design.to_numpy(dtype=float).T
        covariance += np.diag(specific.to_numpy(dtype=float))
        return np.asarray((covariance + covariance.T) / 2.0, dtype=float)

    def residual_covariance(self) -> NDArray[np.float64]:
        if self._state is None:
            raise ValueError("Risk model must be fit before calling residual_covariance.")
        specific = self.specific_variance(self._state.asset_order)
        return np.diag(specific.to_numpy(dtype=float))

    def factor_returns(self) -> pd.DataFrame:
        if self._state is None:
            raise ValueError("Risk model must be fit before calling factor_returns.")
        return self._state.factor_returns.copy()

    def latest_exposures(self) -> pd.DataFrame:
        if self._state is None:
            raise ValueError("Risk model must be fit before accessing exposures.")
        return self._state.latest_raw_exposures.copy()

    def factor_columns(self) -> list[str]:
        if self._state is None:
            raise ValueError("Risk model must be fit before accessing factor columns.")
        return list(self._state.factor_columns)

    def factor_covariance(self, as_of: str | pd.Timestamp | None = None) -> NDArray[np.float64]:
        if self._state is None:
            raise ValueError("Risk model must be fit before reading factor covariance.")
        if as_of is None:
            return self._state.factor_covariance.copy()

        history = self._state.factor_returns.loc[self._state.factor_returns.index < pd.Timestamp(as_of)]
        n_factors = len(self._state.factor_columns)
        if history.empty:
            return np.zeros((n_factors, n_factors), dtype=float)
        if len(history) == 1:
            values = history.iloc[0].to_numpy(dtype=float)
            return np.outer(values, values)
        return np.asarray(LedoitWolf().fit(history.to_numpy(dtype=float)).covariance_, dtype=float)

    def specific_variance(
        self,
        tickers: pd.Index,
        as_of: str | pd.Timestamp | None = None,
    ) -> pd.Series:
        if self._state is None:
            raise ValueError("Risk model must be fit before reading specific risk.")
        if len(tickers) == 0:
            return pd.Series(dtype=float, index=tickers)

        variance = self._state.specific_variance
        if as_of is not None and not self._state.specific_variance_history.empty:
            history = self._state.specific_variance_history
            history = history.loc[history.index < pd.Timestamp(as_of)]
            variance = history.iloc[-1] if not history.empty else pd.Series(dtype=float)
        default = float(variance.median()) if not variance.empty else 0.0
        return variance.reindex(pd.Index(tickers, dtype=object)).fillna(default).astype(float)


def construct_sector_neutral_portfolio(
    alpha: pd.Series,
    risk_model: BARRAStyleRiskModel,
    sector: pd.Series,
    weight_cap: float = 0.05,
) -> pd.Series:
    """Solve a sector-neutral, leverage-capped portfolio."""

    if weight_cap <= 0.0:
        raise ValueError("weight_cap must be positive.")

    alpha_series = _cross_section_series(alpha, "alpha")
    if alpha_series.empty:
        return pd.Series(dtype=float, name="weight")

    sector_series = _cross_section_series(sector, "sector").astype(str)
    aligned_index = alpha_series.index.intersection(sector_series.index)
    if aligned_index.empty:
        return pd.Series(dtype=float, name="weight")

    alpha_series = alpha_series.reindex(aligned_index)
    sector_series = sector_series.reindex(aligned_index)
    exposure_frame = risk_model.latest_exposures().reindex(aligned_index)
    if exposure_frame.empty:
        raise ValueError("Risk model does not have exposures for the requested assets.")

    covariance = risk_model.predict_covariance(exposure_frame)
    covariance = np.asarray((covariance + covariance.T) / 2.0, dtype=float)
    n_assets = len(aligned_index)
    sector_dummies = pd.get_dummies(sector_series, dtype=float).reindex(index=aligned_index).to_numpy(dtype=float).T

    def objective(z: NDArray[np.float64]) -> float:
        weights = z[:n_assets]
        return float(0.5 * weights @ covariance @ weights - alpha_series.to_numpy(dtype=float) @ weights)

    x0 = np.zeros(2 * n_assets, dtype=float)
    bounds = [(-weight_cap, weight_cap)] * n_assets + [(0.0, weight_cap)] * n_assets

    sector_matrix = np.zeros((sector_dummies.shape[0], 2 * n_assets), dtype=float)
    sector_matrix[:, :n_assets] = sector_dummies
    abs_upper = np.zeros((n_assets, 2 * n_assets), dtype=float)
    abs_lower = np.zeros((n_assets, 2 * n_assets), dtype=float)
    for idx in range(n_assets):
        abs_upper[idx, idx] = 1.0
        abs_upper[idx, n_assets + idx] = -1.0
        abs_lower[idx, idx] = -1.0
        abs_lower[idx, n_assets + idx] = -1.0
    gross_row = np.zeros((1, 2 * n_assets), dtype=float)
    gross_row[0, n_assets:] = 1.0

    constraints = [
        LinearConstraint(sector_matrix, np.zeros(sector_matrix.shape[0]), np.zeros(sector_matrix.shape[0])),
        LinearConstraint(abs_upper, -np.inf * np.ones(n_assets), np.zeros(n_assets)),
        LinearConstraint(abs_lower, -np.inf * np.ones(n_assets), np.zeros(n_assets)),
        LinearConstraint(gross_row, -np.inf, np.array([1.0])),
    ]

    result = minimize(
        objective,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Portfolio optimization failed: {result.message}")

    weights = pd.Series(result.x[:n_assets], index=aligned_index, name="weight")
    return weights.where(np.abs(weights) > 1e-12, 0.0)
