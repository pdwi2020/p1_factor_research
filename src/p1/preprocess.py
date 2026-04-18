from __future__ import annotations

import numpy as np
import pandas as pd


def _panel(df: pd.DataFrame | pd.Series) -> tuple[pd.DataFrame, bool]:
    was_series = isinstance(df, pd.Series)
    frame = df.to_frame() if was_series else df.copy()
    if not isinstance(frame.index, pd.MultiIndex):
        raise ValueError("Expected a MultiIndex indexed by ['date', 'ticker'].")
    frame.index = frame.index.set_names(["date", "ticker"])
    return frame.sort_index(), was_series


def _restore(frame: pd.DataFrame, was_series: bool) -> pd.DataFrame | pd.Series:
    if was_series:
        return frame.iloc[:, 0].rename(frame.columns[0])
    return frame


def winsorize(df: pd.DataFrame, lower_pct: float = 1, upper_pct: float = 99) -> pd.DataFrame:
    frame, was_series = _panel(df)

    def _clip(group: pd.DataFrame) -> pd.DataFrame:
        lower = group.quantile(lower_pct / 100.0)
        upper = group.quantile(upper_pct / 100.0)
        return group.clip(lower=lower, upper=upper, axis=1)

    result = frame.groupby(level="date", group_keys=False).apply(_clip)
    return _restore(result, was_series)


def sector_neutralize(df: pd.DataFrame, sector_map: dict) -> pd.DataFrame:
    frame, was_series = _panel(df)
    sectors = frame.index.get_level_values("ticker").map(lambda ticker: sector_map.get(ticker, "Unknown"))

    result = frame.copy()
    for column in frame.columns:
        means = frame[column].groupby([frame.index.get_level_values("date"), sectors]).transform("mean")
        result[column] = frame[column] - means
    return _restore(result, was_series)


def size_neutralize(df: pd.DataFrame, mktcap_series: pd.Series) -> pd.DataFrame:
    frame, was_series = _panel(df)
    aligned_mktcap = mktcap_series.reindex(frame.index).astype(float)
    log_mktcap = np.log(aligned_mktcap.clip(lower=1e-12))

    def _residualize(group: pd.DataFrame) -> pd.DataFrame:
        x = log_mktcap.loc[group.index]
        output = pd.DataFrame(index=group.index, columns=group.columns, dtype=float)

        for column in group.columns:
            y = group[column]
            mask = x.notna() & y.notna()
            if mask.sum() < 2:
                output.loc[mask, column] = y.loc[mask] - y.loc[mask].mean()
                continue
            design = np.column_stack([np.ones(mask.sum()), x.loc[mask].to_numpy()])
            beta = np.linalg.lstsq(design, y.loc[mask].to_numpy(), rcond=None)[0]
            output.loc[mask, column] = y.loc[mask].to_numpy() - design @ beta
        return output

    result = frame.groupby(level="date", group_keys=False).apply(_residualize)
    return _restore(result, was_series)


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    frame, was_series = _panel(df)

    def _zscore(group: pd.DataFrame) -> pd.DataFrame:
        std = group.std(ddof=0).replace(0, np.nan)
        return (group - group.mean()) / std

    result = frame.groupby(level="date", group_keys=False).apply(_zscore)
    return _restore(result, was_series)


def full_preprocess(
    df: pd.DataFrame,
    sector_map: dict,
    mktcap_series: pd.Series,
    lower_pct: float = 1,
    upper_pct: float = 99,
) -> pd.DataFrame:
    processed = winsorize(df, lower_pct=lower_pct, upper_pct=upper_pct)
    processed = sector_neutralize(processed, sector_map)
    processed = size_neutralize(processed, mktcap_series)
    processed = standardize(processed)
    return processed
