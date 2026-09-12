from __future__ import annotations

import pandas as pd

from p1 import run_russell_factor_panel as runner


def test_saved_universe_is_used_without_fetching(tmp_path, monkeypatch) -> None:
    saved = tmp_path / "universe.csv"
    pd.DataFrame({"ticker": ["brk.b", "AAPL", "AAPL"], "shares": [1, 2, 2]}).to_csv(saved, index=False)

    def fetch_current_constituents(**_: object) -> pd.DataFrame:
        raise AssertionError("a saved universe must not trigger a download")

    monkeypatch.setattr(runner, "get_universe", fetch_current_constituents)

    universe = runner.load_universe(source="iwv", strict=True, universe_csv=saved)

    assert universe["ticker"].tolist() == ["BRK-B", "AAPL"]
