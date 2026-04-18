from __future__ import annotations

import pandas as pd


class Universe:
    def __init__(self, min_mktcap_m: float = 50, min_price: float = 5, min_adtv_m: float = 1.0) -> None:
        self.min_mktcap_m = min_mktcap_m
        self.min_price = min_price
        self.min_adtv_m = min_adtv_m

    def filter(self, tickers_df: pd.DataFrame) -> list[str]:
        if tickers_df.empty:
            return []

        df = tickers_df.copy()
        if "ticker" not in df.columns:
            df = df.reset_index().rename(columns={df.index.name or "index": "ticker"})

        column_aliases = {
            "market_cap_m": ["market_cap_m", "mktcap_m", "market_cap"],
            "price": ["price", "close", "adj_close"],
            "adtv_m": ["adtv_m", "dollar_volume_m", "avg_dollar_volume_m"],
        }

        resolved: dict[str, str] = {}
        for canonical, aliases in column_aliases.items():
            for alias in aliases:
                if alias in df.columns:
                    resolved[canonical] = alias
                    break

        required = {"market_cap_m", "price", "adtv_m"}
        missing = required.difference(resolved)
        if missing:
            raise KeyError(f"Missing required columns for universe filtering: {sorted(missing)}")

        filtered = df.loc[
            (df[resolved["market_cap_m"]] >= self.min_mktcap_m)
            & (df[resolved["price"]] >= self.min_price)
            & (df[resolved["adtv_m"]] >= self.min_adtv_m),
            "ticker",
        ]
        return filtered.astype(str).tolist()
