# P1 — Cross-Sectional Equity Factor Research on Russell 3000

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-83%20passing-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> A plain 12-1 momentum spread survives simple trading costs on a real Russell-3000 panel, but it does not survive scrutiny without caveats.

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

This repository is deliberately less promotional than most factor notebooks.

It uses a real broad-universe US equity panel, builds a simple cross-sectional momentum signal, and then reports the result with inference, cost, risk, and capacity diagnostics that are usually skipped.

The result is economically recognizable, visually inspectable, and intentionally modest in its claims.

## Background

Cross-sectional momentum is a sensible place to start because it is already well known.

If a research stack cannot measure an old and heavily studied signal honestly, it has little business presenting more exotic factors as discovery.

That framing matters because factor research is unusually vulnerable to three failure modes.

The first is multiple testing.

The second is pretending that gross returns tell the story.

The third is treating data plumbing as an implementation detail rather than part of the research result.

This repo is built to push against all three.

The committed Russell-3000 panel is large enough to make the exercise realistic.

The sample is still short enough that statistical humility is mandatory.

That combination makes the project useful.

It shows how a standard factor behaves when the surrounding workflow is more serious than the signal itself.

## Methods

- **Signal** — 12-1 momentum formed from the log return between `t-252` and `t-21`, then ranked cross-sectionally each day.
- **Portfolio** — equal-weight long top decile versus short bottom decile, rebalanced daily with book-level dollar neutrality.
- **Costs** — net returns apply `5 + 2` bps per unit of turnover rather than presenting gross and net as interchangeable.
- **Inference** — Newey-West HAC statistics are used for daily alpha inference, with deflated Sharpe used as a reality check.
- **Risk decomposition** — BARRA-style attribution splits total variance into style, sector, and specific components.
- **Capacity** — Almgren-Chriss style capacity is swept across a log-spaced AUM grid from `$1M` to `$1B`.
- **Validation stance** — the committed panel is price-only, so the README stays within what that dataset can support honestly.

## Headline Figures

### Momentum decile spread

![Cumulative return](results/readme_figures/momentum_decile_spread.png)

The cumulative series spans the full panel window and keeps the warm-up visible.

The strategy only becomes investable on `2025-05-22` after the 252-day lookback and 21-day skip are available.

Cumulative growth ends near `1.046x` gross and `1.038x` net.

### IC decay across horizons

![IC decay](results/readme_figures/ic_decay.png)

This chart plots the mean daily Spearman rank IC between the momentum signal and forward returns at `1d`, `5d`, `21d`, `63d`, `126d`, and `252d`.

On the committed panel, IC is mildly positive through `63d`, turns negative by `126d`, and is unavailable at `252d` because the two-year sample is too short after signal formation is respected.

Bootstrap confidence intervals are included where the panel supports them.

### BARRA variance decomposition

![BARRA decomposition](results/readme_figures/barra_variance_decomposition.png)

The published Russell summary reports a book dominated by style risk.

Sector variance is small, specific variance remains material, and the decomposition is reported exactly from the committed artifact rather than inferred from the chart.

### Sharpe by regime

![Sharpe by regime](results/readme_figures/sharpe_by_regime.png)

The repository does not ship a committed VIX series.

The chart therefore uses an honest fallback: low-vol and high-vol month buckets built from 21-day realized volatility on an equal-weight Russell market proxy.

Low-vol months are meaningfully friendlier to the spread than high-vol months.

### Almgren-Chriss capacity curve

![Capacity curve (new)](results/readme_figures/capacity_vs_decay.png)

![Capacity curve (original)](results/russell3000_barra_capacity/capacity_curve.png)

The new chart restages the published capacity sweep with cleaner labeling, a decay color scale, and an explicit annotation showing that break-even is not bracketed within the committed `$1M` to `$1B` grid.

At the top of the sweep, expected net alpha remains about `0.94` bps per day.

That is a statement about the tested range, not an argument for infinite capacity.

## What's in the repo

- `data/panel_russell3000/` contains the committed Russell-3000 price panel used for the README figures.
- `results/russell3000_barra_capacity/` contains the published summary, risk decomposition, and capacity sweep artifacts.
- `results/readme_figures/` contains the five README-specific figures produced by `scripts/render_readme_figures.py`.
- `src/p1/` contains the research pipeline for factor construction, panel assembly, risk attribution, and capacity analysis.
- `tests/` contains 83 tests covering data loading, factor logic, metrics, risk, capacity, and pipeline behavior.
- `memo.md` contains a longer narrative companion to the same published research outputs.

## How to reproduce

```bash
git clone https://github.com/pdwi2020/p1_factor_research.git
cd p1_factor_research
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e .
python scripts/render_readme_figures.py
make backtest
make test   # 83 tests
```

`make backtest` is the main research pipeline entry point.

`python scripts/render_readme_figures.py` only regenerates the README charts from committed artifacts plus the committed Russell panel.

The published BARRA and capacity metrics already live under `results/russell3000_barra_capacity/`.

## Methodology highlights

- **Signal construction** — the factor is intentionally plain: a cross-sectional 12-1 momentum rank with no fundamental overlays.
- **Warm-up discipline** — the charts keep the formation window visible instead of trimming away the non-investable period.
- **Cost realism** — turnover costs are carried through the net series using the published `5 + 2` bps assumption.
- **Inference discipline** — Sharpe is not shown alone; Newey-West `t = 0.43` and deflated Sharpe near `1.00` are kept front and center.
- **Risk framing** — the book is treated as a risk bundle with style, sector, and specific components rather than as a pure alpha stream.
- **Capacity framing** — the Almgren-Chriss sweep is presented as a bounded what-if exercise, not as a final execution answer.
- **López de Prado mindset** — the repo favors purged and skeptical framing over in-sample storytelling even when the signal is simple.

## Honest caveats

- The sample is short.
  The panel runs from `2024-04-19` through `2026-04-17`, which is enough for a realistic first pass but not enough for strong persistence claims.
- The data is price-only.
  Richer factors such as earnings surprise, accruals, or quality need point-in-time fundamentals that are not part of this committed panel.
- The Newey-West result is weak.
  A `0.43` t-statistic is not the profile of a statistically sharp alpha claim.
- Deflated Sharpe is only barely supportive.
  A value around `1.00` is a warning that the edge looks fragile once multiple-testing style skepticism is applied.
- The IC horizon chart hits a real sample boundary.
  `252d` forward IC cannot be estimated honestly after respecting the formation window on a roughly two-year panel.
- The regime split uses a documented fallback.
  Because the committed bundle does not include VIX or SPY returns, the chart uses realized-vol terciles from an equal-weight Russell proxy.
- The capacity sweep is still reduced-form.
  It does not model queue position, venue fragmentation, crowding feedback, or intraday execution shape.

## Project structure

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

- Jegadeesh, N. and Titman, S. (1993). *Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency*.
- Bailey, D. H. and Lopez de Prado, M. (2014). *The Deflated Sharpe Ratio*.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
- Almgren, R. and Chriss, N. (2000). *Optimal Execution of Portfolio Transactions*.
- MSCI Barra documentation and practitioner literature on cross-sectional multifactor risk models.

## Project context (sister repos)

- [`p2_market_maker`](https://github.com/pdwi2020/p2_market_maker) — Avellaneda-Stoikov style market making with microstructure-aware execution extensions.
- [`p3_vol_surface`](https://github.com/pdwi2020/p3_vol_surface) — volatility surface dynamics, calibration, and forecasting comparisons.
- [`p4_stat_arb`](https://github.com/pdwi2020/p4_stat_arb) — statistical arbitrage with multiple-testing control and skeptical validation.
- [`p5_gpu_mc_exotics`](https://github.com/pdwi2020/p5_gpu_mc_exotics) — GPU Monte Carlo for exotic derivatives under richer stochastic-volatility models.

Taken together, the five repos form a coherent research portfolio.

This repo is the broad-universe cross-sectional equity factor leg of that portfolio.

## Notes on the README figures

The five charts under `results/readme_figures/` are generated rather than hand-edited.

They are produced by `scripts/render_readme_figures.py` using only `matplotlib`, `pandas`, and `numpy`.

Published Sharpe and BARRA numbers are sourced from `results/russell3000_barra_capacity/summary.json`.

When an exact requested input is not committed, the fallback is documented in the script and surfaced in the chart annotation.

That is why the regime chart uses an equal-weight Russell proxy and why the `252d` IC bar is marked unavailable.

## License

MIT. See `LICENSE`.

## Data Sources

The download pipeline uses public sources and keeps downloaded data outside version control.

| Source | Use |
| --- | --- |
| SEC company tickers and exchange JSON | Seed universe, exchange, and CIK mapping |
| SEC submissions and companyfacts APIs | Filing metadata and filing-dated balance-sheet fields |
| Yahoo Finance through `yfinance` | Daily OHLCV, market-cap snapshots, and earnings calendars |
| iShares IWV holdings | Russell 3000 proxy used by the standalone panel builder |
| Wikipedia S&P 500 table | Documented fallback universe for the standalone panel builder |

Set `P1_DATA_DIR` to relocate downloaded caches from the default `data/` directory. Set `P1_RESULTS_DIR` to relocate generated outputs from `results/`.
