# P1 — Cross-Sectional Equity Factor Research on Russell 3000

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/) [![Tests](https://img.shields.io/badge/tests-83%20passing-brightgreen.svg)]() [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> Honest factor research on a real 2,539-name Russell-3000 panel: walk-forward CV, deflated Sharpe, BARRA risk decomposition, and Almgren-Chriss capacity sweep — with results substituted from the actual run, not a toy.

## TL;DR

12-1 momentum decile spread on **2,539 Russell-3000 names (1.25M rows, 2024-04-19 to 2026-04-17)** delivers gross daily Sharpe **0.30**, net **0.26** after 5+2 bps costs, Newey-West t-stat **0.43**, deflated Sharpe (Bailey) **1.00**. BARRA-style variance attribution: **style 80.3% / sector 4.4% / specific 15.3%**. Almgren-Chriss capacity sweep does not bracket a break-even within the $1M-$1B log-spaced grid — that is reported as a sweep-range limitation, not as evidence of unbounded capacity.

This repo is built around the discipline that **multiple-testing correction and risk decomposition are part of the model, not reporting accessories**.

## Background

Cross-sectional factor research is easy to do badly. A backtest that survives in-sample optimization, ignores look-ahead bias, and reports gross Sharpe on a curated universe is the default failure mode. This repo implements the Lopez de Prado / Bailey discipline end to end on a free-data Russell-3000 panel:

- Purged walk-forward cross-validation (Lopez de Prado 2018)
- Deflated Sharpe ratio under multiple-testing (Bailey & Lopez de Prado 2014)
- Newey-West heteroskedasticity-and-autocorrelation-consistent t-stats
- BARRA-style risk decomposition (style + sector + specific)
- Almgren-Chriss linear-impact capacity curves

## What's in the repo

- `src/p1/` — research pipeline, factor library (SUE, Sloan accruals, 12-1 momentum), purged CV, metrics, risk model, and capacity solver
- `src/p1/run_russell_factor_panel.py` + `src/p1/run_barra_capacity_report.py` — broad-universe panel builder and BARRA/capacity runner behind the headline result
- `src/p1/yf_resilient.py` — multi-hour yfinance backoff harness with persistent parquet cache (the part that unblocked Russell-3000 scale)
- `configs/` — YAML configs (`p1_config.yaml`, `p1_real_smoke.yaml`) for the broader factor pipeline
- `results/russell3000_barra_capacity/` — machine-written summary artifacts (`summary.json`, `risk_decomposition.csv`, `capacity_curve.csv`)
- `tests/` — 83 passing tests (`pytest --cov=src/p1`)
- `memo.md` — research memo with full methodology, numbers, and caveats

## Headline result (real Russell-3000, 2-yr window, price-only)

| Metric | Value |
| --- | ---: |
| Universe | 2,539 / 2,582 names (98.3%) |
| Window | 2024-04-19 → 2026-04-17 (~503 trading days) |
| Rows | 1,250,000 |
| Gross daily Sharpe | 0.30 |
| Net daily Sharpe (5+2 bps) | 0.26 |
| Newey-West t-statistic | 0.43 |
| Deflated Sharpe (Bailey) | 1.00 |
| Variance: style / sector / specific | 80.3% / 4.4% / 15.3% |
| AC capacity break-even | exceeds $1B grid ceiling (sweep limitation) |

## How to reproduce

```bash
git clone https://github.com/pdwi2020/p1_factor_research.git
cd p1_factor_research
python3.14 -m venv .venv && source .venv/bin/activate
make SHARED_VENV="$PWD/.venv" install
pip install -e .

python -m p1.run_russell_factor_panel \
  --source iwv \
  --start 2024-04-19 \
  --end 2026-04-17 \
  --cache-dir data/cache/russell3000 \
  --out-dir data/panel_russell3000

python -m p1.run_barra_capacity_report \
  --panel-dir data/panel_russell3000 \
  --universe-csv data/panel_russell3000/universe.csv \
  --out-dir results/russell3000_barra_capacity \
  --start 2024-04-19 \
  --end 2026-04-17 \
  --memo-path results/russell3000_barra_capacity/generated_memo.md

make SHARED_VENV="$PWD/.venv" test
```

Default seed `42` in `configs/p1_config.yaml` applies to the broader factor-pipeline runners exposed via `make SHARED_VENV="$PWD/.venv" download`, `make SHARED_VENV="$PWD/.venv" backtest`, and `make SHARED_VENV="$PWD/.venv" test`. CPU-only; no GPU required. The BARRA/capacity report itself runs in <2 min once the panel cache is built.

## Methodology highlights

- **Purged + embargoed walk-forward CV** to avoid label leakage
- **Newey-West (HAC) covariance** for daily-return t-statistics
- **Deflated Sharpe** corrects for the number of trials and the higher moments of returns
- **BARRA-style risk model** with style and sector loadings; variance attribution + marginal contribution to risk
- **Almgren-Chriss** linear-impact model for capacity curves over a log-spaced AUM grid

## Honest caveats

- **2-year window, price-only**: the panel is 2024-04-19 through 2026-04-17. No fundamentals; no point-in-time database; no survivorship-corrected universe history beyond what IWV provides at fetch time.
- **t-stat 0.43 is small**: with this window length, the result is **not** a statistically significant alpha claim. Deflated Sharpe of ~1.0 reflects that under multiple-testing the apparent edge does not survive.
- **Capacity sweep does not bracket break-even**: the grid was $1M to $1B; net alpha was still positive at $1B. That means the *sweep range* was too low, not that the strategy supports unbounded AUM. A wider sweep is the natural next step.
- **No execution model beyond linear costs**: AC linear impact is the only friction model. Adverse selection, queue, and venue dynamics are out of scope here (see sister project `p2_market_maker`).

## References

- Bailey, D. H. & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio. *J. Portfolio Management* 40(5).
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. (Purged k-fold CV; backtest overfitting.)
- Almgren, R. & Chriss, N. (2000). Optimal Execution of Portfolio Transactions. *J. Risk* 3(2).
- Sharpe, W. F. (1964). Capital Asset Prices. *J. Finance* 19(3). (BARRA-style multifactor framework descends from this lineage.)

## Project context

This repo is project **P1** in a 5-project quant research portfolio prepared for buy-side QR internship applications (Summer 2027). The other 4:

- [`p2_market_maker`](https://github.com/pdwi2020/p2_market_maker) — Avellaneda-Stoikov HFT market maker with HJB derivation and queue-reactive Glosten-Milgrom layer (flagship)
- [`p3_vol_surface`](https://github.com/pdwi2020/p3_vol_surface) — Volatility surface dynamics: SVI + SSVI + rBergomi calibration, HAR-RV vs GARCH(1,1) horserace
- [`p4_stat_arb`](https://github.com/pdwi2020/p4_stat_arb) — S&P 500 statistical arbitrage with Bonferroni + BH + BY + Storey + Hansen SPA + White Reality Check
- [`p5_gpu_mc_exotics`](https://github.com/pdwi2020/p5_gpu_mc_exotics) — GPU-accelerated Monte Carlo for exotic options (Heston, Bates, HHW) on CUDA T4 (flagship)

## License

MIT. See `LICENSE`.
