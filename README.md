# P1: momentum research on a broad US equity panel

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/pdwi2020/p1_factor_research/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/pdwi2020/p1_factor_research/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Research question

Does a conventional raw 12–1 momentum signal, a French-three-factor residual-momentum signal, or a volatility-managed version retain positive performance after per-name spread, market-impact, and borrow costs? The registered comparison uses eight fixed variants, selects one using 2008–2016 purged walk-forward results, and reports every variant over the held-out January 2017–April 2026 test window.

## Headline test-window results

The selected variant is `raw_scaled_monthly`. Selection used mean net Sharpe across five chronological folds at `$10M` in assets under management (AUM); all eight variants remain in the test and in the multiple-testing correction. Sharpe ratios below are annualized. The table reports a Newey–West (NW) t-statistic, Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR), and Benjamini–Hochberg (BH) and Benjamini–Yekutieli (BY) decisions. DSR uses `N = 8` trials.

| Variant | Selected | Gross Sharpe | Net Sharpe | NW t | Max drawdown | Turnover | PSR | DSR | BH | BY |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `raw_unscaled_monthly` | No | 0.436367 | 0.045987 | 0.156651 | -0.519634 | 0.028928 | 0.555540 | 0.096779 | No | No |
| `raw_unscaled_weekly` | No | 0.398953 | -0.308799 | -1.055476 | -0.796707 | 0.058421 | 0.170296 | 0.007846 | No | No |
| `raw_scaled_monthly` | Yes | 0.577135 | 0.059822 | 0.200849 | -0.219232 | 0.019840 | 0.572142 | 0.104001 | No | No |
| `raw_scaled_weekly` | No | 0.609410 | -0.259668 | -0.877939 | -0.433519 | 0.035212 | 0.213315 | 0.012343 | No | No |
| `residual_unscaled_monthly` | No | 0.518108 | -0.150212 | -0.505003 | -0.440997 | 0.033203 | 0.323346 | 0.028395 | No | No |
| `residual_unscaled_weekly` | No | 0.510485 | -0.270476 | -0.910506 | -0.499847 | 0.037857 | 0.204100 | 0.011404 | No | No |
| `residual_scaled_monthly` | No | 0.511020 | -0.302789 | -0.961049 | -0.461197 | 0.039165 | 0.177129 | 0.008734 | No | No |
| `residual_scaled_weekly` | No | 0.491010 | -0.440623 | -1.413807 | -0.529238 | 0.043547 | 0.088282 | 0.002513 | No | No |

Source: [`results/published/variants_test.csv`](results/published/variants_test.csv). Each row contains 2,335 live test observations. Neither BH nor BY produces a survivor at the registered 10% discovery rate.

![Cumulative net returns for all variants](results/published/figures/research_cumulative_net.png)

## Data and survivorship bound

The local panel contains 9,065,188 daily rows for 2,554 names from January 3, 2007 through April 17, 2026. It is built from the current iShares IWV equity basket, not historical Russell membership. Coverage rises from 1,373 names in 2007 to 2,554 in 2026. A name is eligible when adjusted price is at least `$5` and trailing 20-day average dollar volume (ADV) is at least `$5M`.

The survivorship artifact compares a current-IWV Up Minus Down (UMD) replica with French UMD. It measures their combined survivorship and universe difference; it is not a pure survivorship estimate.

| Frequency | Overlap | Observations | Correlation | Annualized mean gap | Tracking error |
| --- | --- | ---: | ---: | ---: | ---: |
| Daily | 2008-02-01 to 2026-04-17 | 4,581 | 0.791924 | 0.006202 | 0.123487 |
| Monthly | 2008-02-29 to 2026-03-31 | 218 | 0.745473 | 0.005915 | 0.120171 |

Source: [`results/published/survivorship_bound.csv`](results/published/survivorship_bound.csv).

![Current-IWV UMD replica and French UMD](results/published/survivorship_bound.png)

## Methods

- Raw momentum is the log adjusted-price return from `t-252` to `t-21`.
- Residual momentum uses rolling monthly stock excess-return regressions on French MKT-RF, SMB, and HML. Regressions use at most 36 months, require 24, and aggregate standardized residuals from `t-12` through `t-2`.
- Monthly and weekly variants hold equal-weight top- and bottom-decile legs. A close-of-day signal cannot affect returns until the next observed trading day.
- Volatility-managed variants use the prior 126-day realized portfolio volatility, target 12% annualized volatility, cap leverage at 2, and lag the multiplier one day.
- Per-name trading costs use a trailing 21-observation Corwin–Schultz half-spread and square-root impact `Y × sigma × sqrt(Q / ADV)` with `Y = 1` at the reference setting.
- Borrow costs are 50 basis points annually, or 300 basis points when trailing ADV is below `$10M` or price is below `$10`.
- Selection uses five purged walk-forward folds with a four-week embargo and `$10M` reference AUM.
- Test inference reports Newey–West t-statistics, PSR, DSR with `N = 8`, the Harvey–Liu–Zhu `t > 3` flag, and BH/BY adjusted p-values.

## Costs and capacity

For the selected variant at `$10M`, annualized gross return is `0.074006`; spread, impact, and borrow charges are `0.047790`, `0.011519`, and `0.006971`. Net annualized return is `0.007726`.

The square-root-impact calculation evaluates 41 AUM levels from `$1M` to `$10B`. Portfolio break-even AUM is `$27,881,267`, and net Sharpe reaches half of its `$1M` value at `$9,821,719`. The short leg has negative net return at the bottom of the grid, so its separate break-even and half-Sharpe crossings are not reported.

![Square-root-impact capacity](results/published/figures/research_capacity.png)

Sources: [`costs_sensitivity.csv`](results/published/costs_sensitivity.csv) and [`capacity.csv`](results/published/capacity.csv).

## Limitations

- The universe is the current IWV basket. Historical membership, delisted constituents, and point-in-time holding quantities are unavailable.
- The result therefore includes survivorship and universe-selection effects that the bound cannot separate.
- Prices and volumes come from a public market-data source and have not been reconciled to an institutional reference feed.
- The residual signal is unavailable in the March–May 2009 crash window because the 2007 panel start does not provide enough regression and signal warm-up history.
- Spread, impact, and borrow are daily reduced-form estimates. They do not model intraday scheduling, crowding, locates, recalls, or venue-level execution.
- The value-weighted check uses current holding quantities as a size proxy and is not an additional registered trial.
- Statistical uncertainty remains broad: every 95% net-Sharpe interval crosses zero, and no registered variant survives BH or BY correction.

## Reproduce

Create a Python 3.11 or 3.12 environment and run the offline checks:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
make lint
make test
```

Raw and vendor data are intentionally excluded. Place the extended panel at `data/panel_r3000_2007/` and the normalized French files at `data/french/`, or set `P1_DATA_DIR`. Then regenerate the published study:

```bash
make research
```

To rebuild the French cache, extended panel, survivorship bound, and research outputs:

```bash
make french
make panel-long
make survivorship
make reproduce
```

The first two targets use network sources; `panel-long` is resumable. With the panel and French files already present, `make reproduce` is local and deterministic.

## Repository layout

- `configs/momentum_study.yaml` fixes the registered study parameters.
- `src/p1/momentum_signals.py` implements raw and residual signals, portfolio formation, and volatility targeting.
- `src/p1/research_costs.py` implements per-name costs and capacity calculations.
- `src/p1/momentum_study.py` runs selection, testing, robustness checks, and figure generation.
- `results/published/` contains the small derived tables and figures.
- `docs/preregistration.md` records the design fixed before the study run.
- `memo.md` is the longer research note.

## References

- Jegadeesh, N., and Titman, S. (1993). “Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency.” *Journal of Finance*, 48(1), 65–91.
- Blitz, D., Huij, J., and Martens, M. (2011). “Residual Momentum.” *Journal of Empirical Finance*, 18(3), 506–521.
- Barroso, P., and Santa-Clara, P. (2015). “Momentum Has Its Moments.” *Journal of Financial Economics*, 116(1), 111–120.
- Daniel, K., and Moskowitz, T. J. (2016). “Momentum Crashes.” *Journal of Financial Economics*, 122(2), 221–247.
- Corwin, S. A., and Schultz, P. (2012). “A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices.” *Journal of Finance*, 67(2), 719–760.
- Bailey, D. H., and López de Prado, M. (2014). “The Deflated Sharpe Ratio.” *Journal of Portfolio Management*, 40(5), 94–107.
- Harvey, C. R., Liu, Y., and Zhu, H. (2016). “…and the Cross-Section of Expected Returns.” *Review of Financial Studies*, 29(1), 5–68.

## License

MIT. See [`LICENSE`](LICENSE).
