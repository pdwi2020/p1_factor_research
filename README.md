# P1 — Cross-Sectional Equity Factor Research

A reproducible cross-sectional equity factor research pipeline on the Russell-3000 universe with a BARRA-style risk decomposition and an Almgren-Chriss capacity sweep, run end-to-end on free public data.

**Headline result (Week 4, real Russell-3000 panel, 2024-04-19 to 2026-04-17, 1.25M rows)**: 12-1 momentum decile spread produces gross daily Sharpe 0.30, net Sharpe 0.26 (5+2 bps), Newey-West t-stat 0.43, deflated Sharpe 1.00. Variance attribution: style 80.3%, sector 4.4%, specific 15.3%. Capacity exceeds the $1M-$1B sweep ceiling (a sweep-range limitation, not "we have $1B+ capacity"). Full numbers in `memo.md`; artifacts under `results/russell3000_barra_capacity/`.

## Environment

- Canonical Python environment: `/Volumes/Crucial X9/alpha_engine/.venv`
- Canonical market-data cache: `/Volumes/Crucial X9/data/market_data/p1`
- Operational Python version for this phase: `3.14.3`
- The older root note about `3.11` remains technical debt; it is not the current blocker for P1.

## Reproducibility

- Python: `3.14.3` (shared env at `/Volumes/Crucial X9/alpha_engine/.venv`)
- Seed: `seed: 42` in `configs/p1_config.yaml` and `configs/p1_real_smoke.yaml`
- Data: yfinance + iShares IWV (Russell-3000 proxy); Russell-3000 panel cached at `data/panel_russell3000/` (1.25M rows, ~250 MB)
- Hardware: CPU-only; full Russell-3000 fetch ~35 min on M2; backtest <2 min
- Entry points: `make run` (full pipeline), `make backtest` (alias of run), `make download` (refresh panel), `make test`
- Tests: `make test` — 83 passing

## Commands

```bash
make install
make download
make run
make test
```

Optional config override for bounded live runs:

```bash
make download P1_CONFIG=configs/p1_real_smoke.yaml
make run P1_CONFIG=configs/p1_real_smoke.yaml
```

## Cache Artifacts

`make download` builds and refreshes the following cache files under the configured cache root:

- `universe.parquet`
- `prices.parquet`
- `earnings.parquet`
- `balance_sheet.parquet`
- `sector_map.parquet`
- `sector_map.json`
- supporting bootstrap files such as `exchange_directory.parquet`, `market_snapshot.parquet`, `market_caps.parquet`, and `filings_10k.parquet`

## Research Contract

- Default mode is `data_mode: real`.
- `make run` does not silently fall back to synthetic data.
- Synthetic mode exists only for tests and local development and must be selected explicitly in [`configs/p1_config.yaml`](/Volumes/Crucial%20X9/projects/p1_factor_research/configs/p1_config.yaml).
- Factor scope is fixed to:
  - SUE / PEAD
  - Sloan accruals
- Preprocessing stack is fixed to:
  - winsorize `1/99`
  - sector neutralize
  - size neutralize
  - cross-sectional standardize
- Portfolio construction is fixed to:
  - weekly rebalance
  - quintile sort
  - equal-weight Q5 minus Q1 long-short
  - 5 bps half-spread + 3 bps slippage + 50 bps annual short borrow cost

## Outputs

`make run` writes deterministic outputs under the configured `results_dir`:

- `summary.json`
- `processed_factors.csv`
- `signal_panel.csv`
- `portfolio_returns.csv`
- `cumulative_returns.csv`
- `ic_decay.csv`

Minimal AlphaEngine trace artifacts are written under the configured `alpha_trace_dir`:

- `blueprint.json`
- `ambiguity_log.md`

## Latest Live Run

Latest completed real-data pass:

- config: `configs/p1_real_smoke.yaml`
- cache root: `/Volumes/Crucial X9/data/market_data/p1_smoke_caps`
- results root: `/Volumes/Crucial X9/projects/p1_factor_research/results/real_smoke_caps`
- sample: `2022-01-01` to `2024-12-31`
- held-out test start: `2024-01-01`
- universe: 33 curated large-cap US equities with valid real-data coverage

| Metric | Train | Test | Overall |
| --- | ---: | ---: | ---: |
| Rank IC | -0.0116 | -0.0018 | -0.0082 |
| Pearson IC | -0.0152 | 0.0003 | -0.0099 |
| Raw / Net Sharpe | -0.0860 | -0.0799 | -0.0829 |
| Max Drawdown | -0.2933 | -0.0995 | -0.2933 |
| Deflated Sharpe Ratio | 0.0841 | 0.1377 | 0.0616 |
| Avg Turnover | 0.1877 | 0.1891 | 0.1882 |

Interpretation:

- This smoke run is operationally successful but economically weak.
- The combined signal is not significant on the held-out window.
- Fama-MacBeth slopes are populated, but t-stats remain small:
  - train: `sue -0.126`, `accruals -0.537`
  - test: `sue 1.079`, `accruals 0.309`

## Current Status

The implementation now uses explicit real-data cache loading, weekly factor evaluation, filing-dated accrual alignment, shared-drive environment execution, and minimal AlphaEngine trace generation.

The live smoke run surfaced the main remaining production gap: the default full-scale `configs/p1_config.yaml` workflow is still much heavier than a single interactive session because it attempts a broad public-data build from scratch. The smoke config demonstrates that the end-to-end real path works; scaling that same path to the full intended universe is now a data-volume and rate-limit problem, not a missing-code problem.
