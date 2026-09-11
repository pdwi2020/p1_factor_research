from __future__ import annotations

import json

import numpy as np
import pandas as pd

from p1.run_barra_capacity_report import compute_momentum_signal, decompose_variance_components, main


def _write_synthetic_panel(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=320)
    tickers = [f"T{i:02d}" for i in range(10)]
    panel_dir = tmp_path / "panel"
    panel_dir.mkdir()
    universe_rows = []
    long_rows = []
    prices = {}
    for idx, ticker in enumerate(tickers):
        base = 20.0 + idx
        path = base + np.linspace(0.0, (idx - 4.5) * 0.25, len(dates))
        prices[ticker] = path
        for date, price in zip(dates, path, strict=True):
            long_rows.append({"date": date, "ticker": ticker, "adj_close": price, "volume": 1_000_000 + idx * 50_000})
        universe_rows.append(
            {
                "ticker": ticker,
                "name": ticker,
                "sector": ["Tech", "Health", "Industrials", "Financials", "Energy"][idx % 5],
                "weight_pct": 0.5 + idx * 0.1,
                "shares": np.nan if idx % 3 == 0 else 5_000_000 + idx * 100_000,
            }
        )
    pd.DataFrame(prices, index=dates).to_parquet(panel_dir / "panel_adj_close.parquet")
    pd.DataFrame(long_rows).to_parquet(panel_dir / "panel_long.parquet")
    universe_csv = tmp_path / "universe.csv"
    pd.DataFrame(universe_rows).to_csv(universe_csv, index=False)
    return panel_dir, universe_csv, dates


def test_run_barra_capacity_report_smoke(tmp_path) -> None:
    panel_dir, universe_csv, dates = _write_synthetic_panel(tmp_path)
    out_dir = tmp_path / "results"

    code = main(
        [
            "--panel-dir",
            str(panel_dir),
            "--universe-csv",
            str(universe_csv),
            "--out-dir",
            str(out_dir),
            "--start",
            "2024-01-02",
            "--end",
            dates[-1].date().isoformat(),
        ]
    )

    assert code == 0
    for name in [
        "risk_decomposition.csv",
        "capacity_curve.csv",
        "capacity_curve.png",
        "factor_returns.csv",
        "ic_decay.csv",
        "summary.json",
    ]:
        assert (out_dir / name).exists()
    summary = json.loads((out_dir / "summary.json").read_text())
    assert isinstance(summary["risk_attribution_pct"], dict)
    assert summary["n_live"] == len(dates) - 273
    assert summary["live_start"] == dates[273].date().isoformat()
    assert "gross_annualized_sharpe" in summary
    assert "net_annualized_sharpe" in summary
    assert "gross_sharpe" not in summary
    assert "net_sharpe" not in summary
    assert summary["first_nonpositive_horizon"] in {1, 5, 21, 63, 126, None}
    assert summary["average_daily_one_way_turnover"] > 0.0
    assert not (tmp_path / "memo.md").exists()


def test_compute_momentum_signal() -> None:
    dates = pd.bdate_range("2023-01-02", periods=320)
    prices = pd.DataFrame(
        {
            "WIN": 20.0 + np.linspace(0.0, 18.0, len(dates)),
            "LOSE": 40.0 - np.linspace(0.0, 12.0, len(dates)),
        },
        index=dates,
    )

    momentum = compute_momentum_signal(prices)
    last = momentum.xs(dates[-1], level="date")

    assert last["WIN"] > last["LOSE"]


def test_compute_momentum_signal_requires_full_history() -> None:
    dates = pd.bdate_range("2023-01-02", periods=272)
    prices = pd.DataFrame({"A": np.linspace(10.0, 20.0, len(dates))}, index=dates)

    momentum = compute_momentum_signal(prices)

    assert momentum.dropna().empty


def test_risk_attribution_sums_to_total() -> None:
    weights = pd.Series({"AAA": 0.4, "BBB": -0.4, "CCC": 0.1, "DDD": -0.1})
    design = pd.DataFrame(
        {
            "sector_Tech": [1.0, 1.0, 0.0, 0.0],
            "sector_Fin": [0.0, 0.0, 1.0, 1.0],
            "size": [0.7, -0.4, 0.2, -0.1],
            "momentum": [1.2, -0.8, 0.5, -0.3],
        },
        index=weights.index,
    )
    factor_cov = np.array(
        [
            [0.020, 0.004, 0.001, 0.000],
            [0.004, 0.018, 0.001, 0.000],
            [0.001, 0.001, 0.030, 0.010],
            [0.000, 0.000, 0.010, 0.040],
        ]
    )
    specific = pd.Series({"AAA": 0.05, "BBB": 0.03, "CCC": 0.02, "DDD": 0.01})

    parts = decompose_variance_components(weights, design, factor_cov, specific)

    assert abs(
        parts["momentum_variance"]
        + parts["other_style_variance"]
        + parts["sector_variance"]
        + parts["specific_variance"]
        - parts["total_variance"]
    ) < 1e-6
