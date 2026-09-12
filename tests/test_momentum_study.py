from __future__ import annotations

import json

import numpy as np
import pandas as pd

from p1.deflated_sharpe import deflated_sharpe_ratio
from p1.momentum_study import (
    VARIANT_ORDER,
    _variant_weights,
    build_cost_sensitivity,
    crash_window_label,
    eligibility_changes_by_year,
    load_study_config,
    price_only_context_signals,
    render_research_figures,
    variant_statistics,
)


def test_default_config_fixes_eight_trials() -> None:
    config = load_study_config("configs/momentum_study.yaml")

    assert int(config["inference"]["trials"]) == 8
    assert len(VARIANT_ORDER) == 8
    assert int(config["selection"]["embargo_weeks"]) >= 4
    assert config["costs"]["sensitivity_spread"] == [0.25, 0.5, 1.0]


def test_cost_sensitivity_contains_full_three_way_grid() -> None:
    config = load_study_config("configs/momentum_study.yaml")
    dates = pd.bdate_range("2017-01-03", periods=4)
    coefficients = pd.DataFrame(index=dates)
    coefficients["gross_exposure"] = 2.0
    for prefix in ("", "long_", "short_"):
        coefficients[f"{prefix}gross_return"] = 0.001
        coefficients[f"{prefix}spread_cost"] = 0.0001
        coefficients[f"{prefix}impact_coefficient"] = 1e-8
        coefficients[f"{prefix}borrow_cost"] = 0.00001

    table = build_cost_sensitivity(coefficients, config)

    assert len(table) == 27
    assert set(table["spread_multiplier"]) == {0.25, 0.5, 1.0}
    assert set(table["impact_coefficient"]) == {0.5, 1.0, 2.0}
    assert set(table["borrow_multiplier"]) == {0.5, 1.0, 2.0}


def test_implementation_delay_shifts_final_scaled_weights() -> None:
    dates = pd.bdate_range("2024-01-02", periods=8)
    base = pd.DataFrame(
        {"A": [1.0] * len(dates), "B": [-1.0] * len(dates)},
        index=dates,
    )
    returns = pd.DataFrame(
        {"A": np.linspace(-0.02, 0.03, len(dates)), "B": np.linspace(0.01, -0.02, len(dates))},
        index=dates,
    )
    portfolio_config = {
        "target_volatility": 0.12,
        "volatility_window": 2,
        "volatility_cap": 2.0,
    }

    primary = _variant_weights(base, returns, scaled=True, portfolio_config=portfolio_config)
    delayed = _variant_weights(
        base,
        returns,
        scaled=True,
        portfolio_config=portfolio_config,
        implementation_lag_days=1,
    )

    pd.testing.assert_frame_equal(delayed, primary.shift(1).fillna(0.0))


def test_eligibility_changes_are_reported_by_year() -> None:
    dates = pd.to_datetime(["2019-12-31", "2020-01-02"])
    adjusted = pd.DataFrame({"A": [2.0, 20.0], "B": [20.0, 2.0]}, index=dates)
    raw = pd.DataFrame({"A": [20.0, 2.0], "B": [20.0, 20.0]}, index=dates)
    adv = pd.DataFrame(10_000_000.0, index=dates, columns=["A", "B"])

    changes = eligibility_changes_by_year(
        adjusted,
        raw,
        adv,
        minimum_price=5.0,
        minimum_average_dollar_volume=5_000_000.0,
    ).set_index("year")

    assert changes.loc[2019].to_dict() == {
        "adjusted_only_name_days": 0,
        "raw_only_name_days": 1,
        "total_changed_name_days": 1,
    }
    assert changes.loc[2020].to_dict() == {
        "adjusted_only_name_days": 1,
        "raw_only_name_days": 1,
        "total_changed_name_days": 2,
    }


def test_variant_statistics_uses_eight_trial_dsr() -> None:
    dates = pd.bdate_range("2017-01-03", periods=400)
    net = pd.Series(0.0003 + 0.01 * np.sin(np.arange(len(dates))), index=dates)
    net.iloc[0] = -0.10
    sample = pd.DataFrame(
        {
            "gross_return": net + 0.0001,
            "net_return": net,
            "turnover": 0.05,
        },
        index=dates,
    )

    statistics = variant_statistics(sample, sharpe_variance=0.0025, n_trials=8)

    assert statistics["dsr_n_trials"] == 8
    assert np.isclose(float(statistics["net_max_drawdown"]), -0.10)
    assert statistics["deflated_sharpe_ratio"] == deflated_sharpe_ratio(
        net,
        n_trials=8,
        sharpe_variance=0.0025,
    )


def test_price_only_context_signals_do_not_revise_past() -> None:
    dates = pd.bdate_range("2022-01-03", periods=400)
    prices = pd.DataFrame(
        {
            "A": 20.0 * np.exp(np.arange(400) / 3000.0 + np.sin(np.arange(400)) / 100.0),
            "B": 30.0 * np.exp(np.arange(400) / 4000.0 + np.cos(np.arange(400)) / 120.0),
        },
        index=dates,
    )

    original = price_only_context_signals(prices)
    changed = prices.copy()
    changed.iloc[-1] *= 3.0
    revised = price_only_context_signals(changed)

    for name in original:
        pd.testing.assert_frame_equal(original[name].iloc[:-1], revised[name].iloc[:-1])
    assert set(original) == {
        "one_month_reversal",
        "low_volatility",
        "high_52_week",
        "idiosyncratic_volatility",
    }


def test_figures_are_rendered_from_saved_artifacts(tmp_path) -> None:
    dates = pd.bdate_range("2020-01-02", periods=3)
    summary = {
        "selected_variant": "raw_scaled_monthly",
        "cumulative_net_returns": {
            "dates": [date.date().isoformat() for date in dates],
            "variants": {name: [1.0, 1.01, 1.02] for name in VARIANT_ORDER},
        }
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    pd.DataFrame(
        {
            "variant": VARIANT_ORDER,
            "net_annualized_sharpe": np.linspace(-0.2, 0.5, len(VARIANT_ORDER)),
            "net_sharpe_ci_lower": np.linspace(-0.5, 0.2, len(VARIANT_ORDER)),
            "net_sharpe_ci_upper": np.linspace(0.1, 0.8, len(VARIANT_ORDER)),
        }
    ).to_csv(tmp_path / "variants_test.csv", index=False)
    pd.DataFrame(
        {
            "leg": ["portfolio", "long", "short"] * 2,
            "aum": [1e6] * 3 + [1e7] * 3,
            "net_sharpe": [0.5, 0.3, 0.2, 0.4, 0.25, 0.15],
        }
    ).to_csv(tmp_path / "capacity.csv", index=False)
    pd.DataFrame(
        {
            "event": ["window"] * 3,
            "event_type": ["window"] * 3,
            "variant": ["raw_unscaled_monthly", "raw_scaled_monthly", "residual_unscaled_monthly"],
            "start": ["2020-01-01"] * 3,
            "end": ["2020-01-31"] * 3,
            "cumulative_net_return": [-0.2, -0.1, float("nan")],
        }
    ).to_csv(tmp_path / "crashes.csv", index=False)
    summary["first_live_dates"] = {"residual_unscaled_monthly": "2020-03-02"}
    (tmp_path / "summary.json").write_text(json.dumps(summary))

    render_research_figures(tmp_path)

    assert sorted(path.name for path in (tmp_path / "figures").glob("*.png")) == [
        "research_capacity.png",
        "research_crashes.png",
        "research_cumulative_net.png",
        "research_sharpe_ci.png",
    ]


def test_crash_window_labels_follow_the_calendar_span() -> None:
    assert crash_window_label("2009-03-01", "2009-05-31") == "Mar-May 2009"
    assert crash_window_label("2020-11-01", "2020-11-30") == "Nov 2020"
    assert crash_window_label("2022-01-01", "2022-12-31") == "2022"
    assert crash_window_label("2019-12-01", "2020-02-28") == "Dec 2019-Feb 2020"
