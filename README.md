# P1 — Cross-Sectional Equity Factor Research on Russell 3000

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-83%20passing-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> A price-only 12-1 momentum book on a real Russell-3000 panel survives simple costs, but not statistical skepticism.

## TL;DR

| Metric | Value |
| --- | ---: |
| Universe | 2,539 Russell-3000 names |
| Panel | 1.25M rows, 2024-04-19 to 2026-04-17 |
| Signal | 12-1 momentum decile spread |
| Gross daily Sharpe | 0.30 |
| Net (5+2 bps) Sharpe | 0.26 |
| Newey-West t-stat | 0.43 |
| Deflated Sharpe (Bailey) | 1.00 |
| BARRA decomp | style 80.3% / sector 4.4% / specific 15.3% |

![Momentum decile spread cumulative return](results/readme_figures/momentum_decile_spread.png)

The main point of this repo is discipline, not salesmanship.

It takes a real broad-universe equity panel, builds a simple cross-sectional momentum spread, and reports the result with the tools that usually get skipped in toy factor notebooks: purged validation logic, HAC t-stats, deflated Sharpe, factor-risk attribution, and a capacity sweep with impact.

The signal is economically familiar.

The framing is intentionally harder-nosed than most research repos.

## Background

Cross-sectional momentum is one of the best-known effects in equities.

That is exactly why it is a useful benchmark.

If a repo cannot measure a plain 12-1 momentum spread honestly on a real Russell-3000 panel, it has no business claiming insight on more fragile factors.

This project is built around three practical concerns.

First, factor research is extremely vulnerable to multiple testing.

Second, a gross Sharpe without costs and risk decomposition is mostly a slogan.

Third, broad-universe infrastructure matters: data coverage, panel assembly, and repeatable outputs are part of the research result.

The Russell-3000 run in this repo is therefore not presented as "alpha solved."

It is presented as a realistic first pass on a large US equity universe with published numbers, visible caveats, and machine-written artifacts under `results/`.

## Methods

- Signal construction: 12-1 momentum, defined as the cross-sectional rank of the log return from `t-252` to `t-21`.
- Portfolio formation: equal-weight long top decile versus short bottom decile, rebalanced daily, with book-level dollar neutrality.
- Costs: 5 bps spread plus 2 bps slippage per unit of turnover in the net-return series.
- Inference: Newey-West HAC t-statistics for daily alpha and Bailey-style deflated Sharpe for reality-checking in-sample edge.
- Risk model: compact BARRA-style decomposition into style, sector, and specific variance buckets.
- Capacity: Almgren-Chriss style sweep over a log-spaced AUM grid from `$1M` to `$1B`.
- Validation boundary: the committed Russell panel is price-only, so this README stays within what that data can support honestly.

## Headline Figures

### Momentum decile spread

![Cumulative return](results/readme_figures/momentum_decile_spread.png)

The cumulative series is plotted over the full panel window, not just the investable subwindow.

That makes the warm-up explicit: the first `252 + 21` trading days are signal formation, so the spread only becomes live on `2025-05-22`.

Gross cumulative growth ends near `1.046x`; net ends near `1.038x`.

### IC decay across horizons

![IC decay](results/readme_figures/ic_decay.png)

This chart uses Spearman rank correlation between the momentum signal and forward `h`-day return for `h = 1, 5, 21, 63, 126, 252`.

On the committed panel, IC is mildly positive through `63d`, negative by `126d`, and unavailable at `252d` because the two-year window is too short once the 12-1 formation period is applied.

The bars include bootstrap confidence intervals where the sample exists.

### BARRA variance decomposition

![BARRA decomposition](results/readme_figures/barra_variance_decomposition.png)

The decomposition is reported exactly from the published Russell summary artifact.

Style risk dominates the book, sector risk is small, and specific risk remains material.

That is consistent with a single-factor long-short portfolio on a large universe.

### Sharpe by regime

![Sharpe by regime](results/readme_figures/sharpe_by_regime.png)

The repo does not ship a committed VIX series.

The figure therefore uses an honest fallback: monthly realized-vol terciles from the equal-weight Russell daily return proxy.

Low-vol months are much friendlier to the spread than high-vol months; the middle tercile is omitted to keep the comparison focused.

### Almgren-Chriss capacity curve

![Capacity curve (new)](results/readme_figures/capacity_vs_decay.png)
![Capacity curve (original)](results/russell3000_barra_capacity/capacity_curve.png)

The new figure restages the published capacity sweep with cleaner labeling, a degradation color scale, and an explicit annotation that break-even is not bracketed within the committed `$1M` to `$1B` grid.

At the grid ceiling, expected net alpha is still roughly `0.94` bps per day.

That is a sweep-range limitation, not evidence of unlimited capacity.

## What's In The Repo

- `src/p1/` contains the factor, panel, metrics, risk, and capacity logic.
- `data/panel_russell3000/` holds the committed Russell-3000 price panel used for the README figures.
- `results/russell3000_barra_capacity/` holds the published machine-written summary, decomposition, and capacity artifacts.
- `results/readme_figures/` holds the five README-specific charts rendered by `scripts/render_readme_figures.py`.
- `tests/` contains 83 collected tests spanning data loading, factor construction, risk, capacity, and pipeline behavior.
- `memo.md` contains the longer-form research narrative tied to the same published artifacts.

## How To Reproduce

```bash
git clone https://github.com/pdwi2020/p1_factor_research.git
cd p1_factor_research
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/render_readme_figures.py
make backtest
make test   # 83 tests
```

`make backtest` is the repo's default research pipeline entrypoint.

`scripts/render_readme_figures.py` only regenerates the README charts from committed artifacts and the committed Russell panel.

The headline BARRA and capacity numbers already live under `results/russell3000_barra_capacity/`.

## Methodology Highlights

- Cross-sectional signal only. The Russell run is intentionally price-only, so 12-1 momentum is the cleanest honest signal available on the committed panel.
- Warm-up made explicit. The README charts keep the pre-trade formation window visible instead of silently trimming it away.
- Sector-aware risk reporting. The portfolio is not described as a pure alpha stream; it is decomposed into style, sector, and specific variance buckets.
- Costs included. Net returns apply `5 + 2` bps per unit of turnover rather than pretending gross and net are interchangeable.
- Statistical humility. A gross Sharpe near `0.30` is reported together with `t = 0.43` and deflated Sharpe near `1.00`.
- Capacity treated as a sweep, not an answer. The repo reports what the published grid says and does not extrapolate past it.

## Honest Caveats

- The Russell panel is short. The date range is `2024-04-19` through `2026-04-17`, which is enough for a first live read, not enough for strong persistence claims.
- The data is price-only. Richer factor families such as earnings surprise or accruals need point-in-time fundamentals that are not attached to this panel yet.
- The Newey-West t-statistic is small. `0.43` is not the profile of a statistically sharp alpha claim.
- Deflated Sharpe is at the edge. A value around `1.00` is a reminder that the apparent edge is fragile once reality-check style skepticism is applied.
- The IC horizon chart has a real data limit. `252d` forward IC cannot be estimated on this committed window after the 12-1 formation period.
- Regime classification uses a fallback market proxy. Because the committed bundle does not include VIX or SPY, the regime split uses realized-vol terciles of equal-weight Russell returns.
- Capacity is still reduced-form. The Almgren-Chriss sweep does not model queue position, intraday seasonality, venue fragmentation, or crowding feedback.

## Project Structure

```text
.
|-- README.md
|-- LICENSE
|-- Makefile
|-- memo.md
|-- configs/
|   |-- p1_config.yaml
|   `-- p1_real_smoke.yaml
|-- data/
|   |-- panel_russell3000/
|   |   |-- panel_adj_close.parquet
|   |   |-- panel_long.parquet
|   |   `-- universe.csv
|   `-- panel_smoke_100/
|-- results/
|   |-- readme_figures/
|   |   |-- momentum_decile_spread.png
|   |   |-- ic_decay.png
|   |   |-- barra_variance_decomposition.png
|   |   |-- sharpe_by_regime.png
|   |   `-- capacity_vs_decay.png
|   |-- russell3000_barra_capacity/
|   |   |-- summary.json
|   |   |-- risk_decomposition.csv
|   |   |-- capacity_curve.csv
|   |   `-- capacity_curve.png
|   `-- real_smoke_caps/
|-- scripts/
|   |-- render_readme_figures.py
|   `-- soak_100.py
|-- src/
|   `-- p1/
|       |-- run_russell_factor_panel.py
|       |-- run_barra_capacity_report.py
|       |-- capacity.py
|       |-- metrics.py
|       |-- risk_model.py
|       `-- yf_resilient.py
`-- tests/
```

## References

- Jegadeesh, N. and Titman, S. (1993). Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency.
- Bailey, D. H. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
- Almgren, R. and Chriss, N. (2000). Optimal Execution of Portfolio Transactions.
- MSCI Barra documentation and practitioner literature on cross-sectional multifactor risk models.

## Project Context (Sister Repos)

- [`p2_market_maker`](https://github.com/pdwi2020/p2_market_maker): Avellaneda-Stoikov market making with queue-aware microstructure extensions.
- [`p3_vol_surface`](https://github.com/pdwi2020/p3_vol_surface): volatility surface dynamics, calibration, and forecasting comparisons.
- [`p4_stat_arb`](https://github.com/pdwi2020/p4_stat_arb): statistical arbitrage with multiple-testing control and reality-check style validation.
- [`p5_gpu_mc_exotics`](https://github.com/pdwi2020/p5_gpu_mc_exotics): GPU Monte Carlo for exotic options under richer stochastic-volatility models.

Taken together, the five repos form a coherent quantitative research portfolio.

This repo is the broad-universe cross-sectional equity factor leg of that portfolio.

## Notes On The README Figures

The five charts under `results/readme_figures/` are generated, not hand-drawn.

They are produced by `scripts/render_readme_figures.py` using only `matplotlib`, `pandas`, and `numpy`.

Published Sharpe and BARRA numbers are sourced from `results/russell3000_barra_capacity/summary.json`.

When an input is not committed exactly as requested, the fallback is documented in the script and reflected in the chart annotation.

That is why the regime chart uses an equal-weight Russell proxy and the IC chart marks `252d` as unavailable.

## License

MIT. See `LICENSE`.
