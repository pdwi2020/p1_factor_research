from __future__ import annotations

import numpy as np
import pandas as pd


def _panel_series(data: pd.DataFrame | pd.Series, name: str) -> pd.Series:
    if isinstance(data, pd.DataFrame):
        if name in data.columns:
            series = data[name]
        elif data.shape[1] == 1:
            series = data.iloc[:, 0]
        else:
            series = data.mean(axis=1)
    else:
        series = data
    if not isinstance(series.index, pd.MultiIndex):
        raise ValueError("Expected a MultiIndex indexed by ['date', 'ticker'].")
    series.index = series.index.set_names(["date", "ticker"])
    return series.sort_index().rename(name)


def _panel_frame(data: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(data, pd.Series):
        frame = data.to_frame("signal")
    else:
        frame = data.copy()
    if not isinstance(frame.index, pd.MultiIndex):
        raise ValueError("Expected a MultiIndex indexed by ['date', 'ticker'].")
    frame.index = frame.index.set_names(["date", "ticker"])
    return frame.sort_index()


def information_coefficient(signals: pd.DataFrame | pd.Series, forward_returns: pd.DataFrame | pd.Series) -> dict:
    signal_series = _panel_series(signals, "signal")
    forward_series = _panel_series(forward_returns, "forward_return")
    aligned = pd.concat([signal_series, forward_series], axis=1, join="inner").dropna()

    if aligned.empty:
        return {"rank_ic": 0.0, "pearson_ic": 0.0}

    def _per_date(group: pd.DataFrame) -> pd.Series:
        if group["signal"].nunique(dropna=True) <= 1 or group["forward_return"].nunique(dropna=True) <= 1:
            return pd.Series({"rank_ic": 0.0, "pearson_ic": 0.0})
        return pd.Series(
            {
                "rank_ic": group["signal"].corr(group["forward_return"], method="spearman"),
                "pearson_ic": group["signal"].corr(group["forward_return"], method="pearson"),
            }
        )

    ic_by_date = aligned.groupby(level="date").apply(_per_date)
    return {
        "rank_ic": float(ic_by_date["rank_ic"].fillna(0.0).mean()),
        "pearson_ic": float(ic_by_date["pearson_ic"].fillna(0.0).mean()),
    }


IC_HORIZONS = (1, 5, 21, 63, 126)


def ic_decay(
    signals_df: pd.DataFrame | pd.Series,
    returns_df: pd.DataFrame | pd.Series,
    horizons: tuple[int, ...] = IC_HORIZONS,
) -> pd.Series:
    """Measure rank IC against cumulative forward log returns."""

    signal_series = _panel_series(signals_df, "signal")
    return_series = _panel_series(returns_df, "forward_return")
    if any(horizon <= 0 for horizon in horizons):
        raise ValueError("horizons must contain positive integers.")

    log_returns = np.log1p(return_series.unstack("ticker")).replace([np.inf, -np.inf], np.nan)
    decay: dict[int, float] = {}
    for horizon in horizons:
        cumulative = log_returns.rolling(window=horizon, min_periods=horizon).sum().shift(-(horizon - 1))
        cumulative_forward = cumulative.stack(future_stack=True).rename("forward_return")
        cumulative_forward.index = cumulative_forward.index.set_names(["date", "ticker"])
        decay[horizon] = information_coefficient(signal_series, cumulative_forward)["rank_ic"]
    return pd.Series(decay, name="rank_ic_decay")


def first_nonpositive_horizon(decay: pd.Series) -> int | None:
    crossing = pd.Series(decay).dropna()
    crossing = crossing.loc[crossing <= 0.0]
    return int(crossing.index[0]) if not crossing.empty else None


def fama_macbeth(signals_df: pd.DataFrame | pd.Series, returns_df: pd.DataFrame | pd.Series, newey_west_lags: int = 4) -> dict:
    try:
        import statsmodels.api as sm
    except ModuleNotFoundError:
        sm = None

    signal_frame = _panel_frame(signals_df)
    return_series = _panel_series(returns_df, "forward_return")
    aligned = signal_frame.join(return_series, how="inner").dropna()
    if aligned.empty:
        return {"coefficients": {}, "t_stats": {}, "n_periods": 0}

    factor_cols = [col for col in aligned.columns if col != "forward_return"]
    lambdas: list[pd.Series] = []

    for date, group in aligned.groupby(level="date"):
        if len(group) <= len(factor_cols):
            continue
        y = group["forward_return"].to_numpy(dtype=float)
        x_raw = group[factor_cols].to_numpy(dtype=float)
        if sm is not None:
            x = sm.add_constant(x_raw, has_constant="add")
            params = sm.OLS(y, x).fit().params[1:]
        else:
            x = np.column_stack([np.ones(len(group)), x_raw])
            params = np.linalg.lstsq(x, y, rcond=None)[0][1:]
        lambdas.append(pd.Series(params, index=factor_cols, name=date))

    if not lambdas:
        return {"coefficients": {}, "t_stats": {}, "n_periods": 0}

    lambda_frame = pd.DataFrame(lambdas).sort_index()
    coefficients = lambda_frame.mean().to_dict()
    t_stats: dict[str, float] = {}
    for column in lambda_frame.columns:
        sample = lambda_frame[column].to_numpy(dtype=float)
        if sm is not None:
            model = sm.OLS(sample, np.ones((len(lambda_frame), 1))).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": newey_west_lags},
            )
            t_stats[column] = float(model.tvalues[0])
        else:
            t_stats[column] = _newey_west_mean_tstat(sample, newey_west_lags)

    return {"coefficients": coefficients, "t_stats": t_stats, "n_periods": int(len(lambda_frame))}


def _newey_west_mean_tstat(sample: np.ndarray, max_lags: int) -> float:
    series = np.asarray(sample, dtype=float)
    if series.size < 2:
        return 0.0
    centered = series - series.mean()
    length = len(series)
    gamma0 = float(np.dot(centered, centered) / length)
    long_run_variance = gamma0
    for lag in range(1, min(max_lags, length - 1) + 1):
        autocov = float(np.dot(centered[lag:], centered[:-lag]) / length)
        weight = 1.0 - lag / (max_lags + 1.0)
        long_run_variance += 2.0 * weight * autocov
    if long_run_variance <= 0.0:
        return 0.0
    standard_error = np.sqrt(long_run_variance / length)
    if standard_error == 0.0 or np.isnan(standard_error):
        return 0.0
    return float(series.mean() / standard_error)


def sharpe_ratio(returns: pd.Series, freq: int = 52) -> float:
    clean = pd.Series(returns).dropna()
    std = clean.std()
    if clean.empty or std == 0 or pd.isna(std):
        return 0.0
    return float(np.sqrt(freq) * clean.mean() / std)


def max_drawdown(cum_returns: pd.Series) -> float:
    cumulative = pd.Series(cum_returns).dropna()
    if cumulative.empty:
        return 0.0
    drawdowns = (cumulative / cumulative.cummax()) - 1.0
    return float(drawdowns.min())
