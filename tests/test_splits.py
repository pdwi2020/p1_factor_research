from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from p1.panel import UNSCREENED_PANEL_FILENAME, load_panel
from p1.splits import add_raw_close, enrich_panel, normalize_split_history, raw_close_from_splits


def test_raw_close_reverses_forward_and_reverse_splits() -> None:
    dates = pd.to_datetime(["2018-01-02", "2018-06-01", "2019-01-02", "2019-06-03", "2020-01-02"])
    close = pd.Series([25.0, 30.0, 32.0, 300.0, 310.0], index=dates)
    splits = pd.Series(
        [2.0, 0.1],
        index=pd.to_datetime(["2019-01-02", "2020-01-02"]),
    )

    raw = raw_close_from_splits(close, splits)

    assert raw.tolist() == pytest.approx([5.0, 6.0, 3.2, 30.0, 310.0])


def test_add_raw_close_uses_each_names_cached_history(tmp_path) -> None:
    pd.DataFrame({"date": ["2020-01-02"], "ratio": [2.0]}).to_csv(tmp_path / "A.csv", index=False)
    pd.DataFrame(columns=["date", "ratio"]).to_csv(tmp_path / "B.csv", index=False)
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2019-12-31", "2020-01-02"] * 2),
            "ticker": ["A", "A", "B", "B"],
            "close": [50.0, 51.0, 20.0, 21.0],
        }
    )

    enriched = add_raw_close(panel, tmp_path)

    actual = enriched.set_index(["ticker", "date"])["raw_close"]
    assert actual.loc[("A", pd.Timestamp("2019-12-31"))] == pytest.approx(100.0)
    assert actual.loc[("A", pd.Timestamp("2020-01-02"))] == pytest.approx(51.0)
    assert actual.loc[("B", pd.Timestamp("2019-12-31"))] == pytest.approx(20.0)


def test_normalize_split_history_combines_same_day_events() -> None:
    values = pd.Series(
        [2.0, 3.0],
        index=pd.to_datetime(["2020-01-02 14:30Z", "2020-01-02 15:30Z"]),
    )

    normalized = normalize_split_history(values)

    assert normalized.to_dict(orient="records") == [
        {"date": pd.Timestamp("2020-01-02"), "ratio": 6.0}
    ]


def test_enrich_panel_screens_from_the_unscreened_panel_and_is_repeatable(tmp_path) -> None:
    panel_dir = tmp_path / "panel"
    split_dir = tmp_path / "splits"
    panel_dir.mkdir()
    split_dir.mkdir()
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    rows: list[dict[str, object]] = []
    for ticker, prices, volumes in (
        ("HALF", [10.0, 20.0, 20.0], [1_000.0, 500.0, 500.0]),
        ("CRASH", [10.0, 4.0, 4.2], [1_000.0, 2_300.0, 2_000.0]),
    ):
        for date, price, volume in zip(dates, prices, volumes, strict=True):
            rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "adj_close": price,
                    "raw_close": float("nan"),
                    "volume": volume,
                }
            )
    pd.DataFrame(rows).to_parquet(panel_dir / UNSCREENED_PANEL_FILENAME, index=False)
    for ticker in ("HALF", "CRASH"):
        pd.DataFrame(columns=["date", "ratio"]).to_csv(split_dir / f"{ticker}.csv", index=False)

    first = enrich_panel(panel_dir, split_dir)
    first_flags = pd.read_csv(panel_dir / "bad_prints.csv")
    second = enrich_panel(panel_dir, split_dir)
    long_panel, wide_panel = load_panel(panel_dir)

    assert_frame_equal(first, second)
    assert_frame_equal(first_flags, pd.read_csv(panel_dir / "bad_prints.csv"))
    assert first_flags.set_index("ticker")["flag_type"].to_dict() == {
        "CRASH": "large_move_review",
        "HALF": "split_boundary",
    }
    halved = long_panel["ticker"].eq("HALF") & long_panel["date"].eq(dates[1])
    assert long_panel.loc[halved, "adj_close"].isna().all()
    assert long_panel.loc[long_panel["ticker"].eq("CRASH"), "adj_close"].notna().all()
    assert long_panel["raw_close"].notna().sum() == 5
    assert wide_panel.shape == (3, 2)
