# P1: momentum research on a broad US equity panel

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/pdwi2020/p1_factor_research/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/pdwi2020/p1_factor_research/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Research question

Does a conventional raw 12-1 momentum signal, a French-three-factor residual-momentum signal, or a volatility-managed version retain positive performance after per-name spread, market-impact, and borrow costs? The registered comparison uses eight fixed variants, selects one using 2008-2016 purged walk-forward results, and reports every variant over the held-out January 2017-April 2026 window.

## Hypotheses and outcomes

- H1: raw 12-1 momentum has positive net Sharpe out of sample.
- H2: residual momentum beats raw momentum on net Sharpe and crash
  drawdown.
- H3: volatility scaling reduces crash drawdowns and raises Sharpe.
- H4: no variant clears both a Newey-West t-statistic above 3 and a
  Deflated Sharpe Ratio above 0.95. This is the expected result.

The preregistration fixed these hypotheses but not the operational tests below. The tests were defined after the first run, as recorded in the preregistration amendments.

| Hypothesis | Test applied (defined after the run) | Statistic | Supported |
| --- | --- | --- | :---: |
| H1 | `raw_unscaled_monthly` net Sharpe is positive | -0.008 | No |
| H2 | Residual monthly improves both net Sharpe and worst comparable crash drawdown versus raw monthly | Sharpe -0.202 vs -0.008; drawdown -0.159 vs -0.315 | No |
| H3 | Scaling lowers the worst registered crash drawdown and raises net Sharpe for every signal and frequency | Raw monthly drawdown -0.185 vs -0.586. Net Sharpe, scaled vs unscaled: raw monthly 0.012 vs -0.008, raw weekly -0.288 vs -0.340, residual monthly -0.389 vs -0.202, residual weekly -0.543 vs -0.335 | Partly |
| H4 | Any of eight variants exceeds both registered thresholds | 0 of 8; maximum NW t 0.039, maximum DSR 0.075 | Yes |

H3 is partly supported. Scaling lowered the drawdown in every registered crash window and raised net Sharpe for the raw signal, but it lowered net Sharpe for the residual signal. The registered crash windows cover only the raw monthly pair.

![Registered crash windows](results/published/figures/research_crashes.png)

Residual momentum has no positions in the Mar-May 2009 window. Its signal needs at least 24 months of regression history and then 11 months of residuals from a panel that starts in January 2007, so it first trades in February 2010.

## Headline test-window results

The selected variant is `raw_scaled_monthly`. Selection used mean net Sharpe across five chronological folds at `$10M` in assets under management (AUM); all eight variants remain in the test and multiple-testing correction. Sharpe ratios are annualized. Each row has 2,334 live test observations.

| Variant | Selected | Gross Sharpe | Net Sharpe | NW t | Max drawdown | Turnover | PSR | DSR | BH | BY |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `raw_unscaled_monthly` | No | 0.373 | -0.008 | -0.026 | -0.546 | 0.029 | 0.491 | 0.067 | No | No |
| `raw_unscaled_weekly` | No | 0.365 | -0.340 | -1.166 | -0.804 | 0.058 | 0.146 | 0.005 | No | No |
| `raw_scaled_monthly` | Yes | 0.518 | 0.012 | 0.039 | -0.234 | 0.020 | 0.514 | 0.075 | No | No |
| `raw_scaled_weekly` | No | 0.568 | -0.288 | -0.974 | -0.440 | 0.035 | 0.189 | 0.009 | No | No |
| `residual_unscaled_monthly` | No | 0.432 | -0.202 | -0.698 | -0.479 | 0.033 | 0.269 | 0.018 | No | No |
| `residual_unscaled_weekly` | No | 0.391 | -0.335 | -1.151 | -0.554 | 0.037 | 0.152 | 0.006 | No | No |
| `residual_scaled_monthly` | No | 0.388 | -0.389 | -1.269 | -0.518 | 0.038 | 0.116 | 0.004 | No | No |
| `residual_scaled_weekly` | No | 0.331 | -0.543 | -1.752 | -0.589 | 0.042 | 0.047 | 0.001 | No | No |

Source: [`results/published/variants_test.csv`](results/published/variants_test.csv). Neither BH nor BY produces a survivor at the registered 10% discovery rate.

**What the results say.** Momentum still ranks US stocks before costs, with a gross Sharpe between 0.33 and 0.57 for every variant. At `$10M`, estimated spread, impact, and borrow costs of about 6.5% a year absorb nearly all of it, and no variant earns a reliable net return. Volatility scaling is the one clear improvement: it cut the 2009 crash loss from 54% to 16% and the test-window maximum drawdown from 55% to 23%. Residual momentum trails raw momentum after costs in three of four pairings. The conclusion is most sensitive to the spread model, the largest and least certain cost. The [memo](memo.md) discusses each result in detail.

![Test-window net Sharpe with 95% intervals](results/published/figures/research_sharpe_ci.png)

![Cumulative net returns for all variants](results/published/figures/research_cumulative_net.png)

## Data and survivorship bound

The local panel contains 9,062,772 daily rows for 2,554 names from January 3, 2007 through April 16, 2026. It is built from the current iShares IWV equity basket, not historical Russell membership. Coverage rises from 1,373 names in 2007 to 2,554 in 2026. The final date has 2,207 eligible names.

The builder rejects a trailing date below 99% name coverage, and the split step then screens the panel. It excludes price fields on 14 split-boundary rows, 122 spike-and-revert rows, and one non-finite return, 136 unique rows in all. A day whose price and volume jumps mirror each other counts as a split error only when a split is listed for the name within five observations or the price factor is a standard split ratio. The 36 other such days, including AIG on 2008-09-15 and the 2020-03-09 oil-price collapse, are kept and listed for review in `data/panel_r3000_2007/bad_prints.csv` with 233 other large positive returns. Price thresholds use reconstructed traded closes. Dollar volume is the split-adjusted close times split-adjusted volume, which equals traded dollar volume. Adjusted closes remain the return input.

The survivorship artifact compares a current-IWV Up Minus Down (UMD) replica with French UMD. The replica uses trailing 20-day average dollar volume as a point-in-time size proxy and caps each name at 5% of a leg. It measures the combined survivorship and universe difference, not a pure survivorship estimate.

| Frequency | Overlap | Observations | Correlation | Annualized mean gap | Tracking error |
| --- | --- | ---: | ---: | ---: | ---: |
| Daily | 2008-02-01 to 2026-04-16 | 4,580 | 0.939 | 0.001 | 0.062 |
| Monthly | 2008-02-29 to 2026-03-31 | 218 | 0.934 | 0.003 | 0.057 |

Source: [`results/published/survivorship_bound.csv`](results/published/survivorship_bound.csv).

![Current-IWV UMD replica and French UMD](results/published/survivorship_bound.png)

## Methods

- Raw momentum is the log adjusted-price return from `t-252` to `t-21`.
- Residual momentum uses one-step out-of-sample monthly regressions on French MKT-RF, SMB, and HML. Regressions use at most 36 preceding months, require 24, and aggregate standardized residuals from `t-11` through `t-1`.
- Monthly and weekly variants hold equal-weight top- and bottom-decile legs. A close-`t` target earns the close-`t` through close-`t+1` return recorded on `t+1`.
- Volatility-managed variants use the prior 126-day realized portfolio volatility, target 12% annualized volatility, cap leverage at 2, and lag the multiplier one day.
- Per-name costs use a trailing 21-observation Corwin-Schultz half-spread, square-root impact `Y x sigma x sqrt(Q / ADV)`, and annual borrow charges.
- The `$5` eligibility and `$10` hard-borrow price rules use reconstructed traded prices. Dollar volume is split-adjusted close times split-adjusted volume. Borrow is 50 basis points annually, or 300 basis points when trailing ADV is below `$10M` or traded price is below `$10`.
- Selection uses five purged walk-forward folds with a four-week embargo and `$10M` reference AUM. The initial 2008-01-01 through 2009-07-01 block includes the 2009 momentum crash and is training history that is never scored. The volatility-scaled residual variants have only about 93 live days in fold 1.
- Test inference reports Newey-West t-statistics, PSR, DSR with `N = 8`, the Harvey-Liu-Zhu `t > 3` flag, and BH/BY adjusted p-values.

## Costs, robustness, and capacity

For the selected variant at `$10M`, annualized gross return is 0.066. Spread, impact, and borrow charges are 0.047, 0.011, and 0.007, and annualized net return is 0.001. At the primary impact and borrow settings, halving the spread raises net Sharpe from 0.012 to 0.195. Delaying implementation by one additional trading day produces net Sharpe 0.028. The dollar-volume-weighted check, which weights names by trailing 20-day dollar volume with a 5% cap, produces net Sharpe 0.273.

The sensitivity artifact contains the full 27-row spread-impact-borrow grid, and the separate half-spread artifact reports all eight variants. The capacity calculation evaluates 41 AUM levels from `$1M` to `$10B`. Portfolio break-even AUM is `$12.91M`, and net Sharpe reaches half of its `$1M` value at `$5.29M`. The short leg is already net negative at `$1M`, so its separate crossings are not reported.

![Square-root-impact capacity](results/published/figures/research_capacity.png)

Sources: [`costs_sensitivity.csv`](results/published/costs_sensitivity.csv), [`spread_half_robustness.csv`](results/published/spread_half_robustness.csv), [`implementation_lag_robustness.csv`](results/published/implementation_lag_robustness.csv), and [`capacity.csv`](results/published/capacity.csv).

## Limitations

- The current-IWV universe omits names that left before the holdings snapshot and is not point-in-time Russell membership.
- The survivorship comparison measures a combined universe and survivorship difference that it cannot separate causally.
- Prices, volumes, and split histories come from a public market-data source and have not been reconciled to an institutional reference feed.
- The bad-print screen keeps a mirrored price and volume jump unless a split is listed or the factor is a standard ratio. Five of the 36 kept days rebound by more than 50% on the next day.
- The residual signal is unavailable in the March-May 2009 crash window because the 2007 panel start does not provide enough regression and aggregation warm-up history.
- Spread, impact, and borrow are daily reduced-form estimates; they omit intraday scheduling, crowding, locates, recalls, and venue-level execution.
- Trailing dollar volume is a point-in-time size proxy, not market capitalization.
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

Raw and vendor data are intentionally excluded. Place the extended panel at `data/panel_r3000_2007/`, split histories at `data/splits/`, and normalized French files at `data/french/`, or set `P1_DATA_DIR`. Then regenerate the published study:

```bash
make reproduce
```

To rebuild all external inputs first:

```bash
make french
make panel-long
make splits
make reproduce
```

The first three targets use network sources; `panel-long` and `splits` are resumable. `make panel-long` writes an unscreened panel, and `make splits` adds traded closes and screens it. With their inputs present, `make reproduce` is local and deterministic.

To rebuild the panel from the local download cache with the saved universe and no network access, run `make panel-long PANEL_LONG_UNIVERSE=data/panel_r3000_2007/universe.csv OFFLINE=1` and then `make splits`.

## Repository layout

- `configs/momentum_study.yaml` fixes the registered study parameters.
- `src/p1/run_russell_factor_panel.py` is the panel builder behind `make panel-long`, with `--universe-csv` and `--offline` for cache-only rebuilds.
- `src/p1/panel.py` builds the price panel and implements the bad-print screen.
- `src/p1/splits.py` caches split histories, reconstructs traded closes, and screens the panel.
- `src/p1/french_data.py` downloads and normalizes the Ken French factor files.
- `src/p1/survivorship_bound.py` builds the current-IWV UMD replica and compares it with French UMD.
- `src/p1/momentum_signals.py` implements signals, portfolio formation, and volatility targeting.
- `src/p1/research_costs.py` implements per-name costs and capacity calculations.
- `src/p1/momentum_study.py` runs selection, testing, robustness checks, and figure generation.
- Other modules under `src/p1/` support the 2024-2026 baseline report and the SUE/Sloan pilot described in the memo appendix.
- `tests/` holds the offline test suite that CI runs on Python 3.11 and 3.12.
- `results/published/` contains derived study tables and figures.
- `results/published/baseline_2024_2026/` isolates the shorter baseline report.
- `docs/preregistration.md` records the original design and dated amendments.
- `memo.md` is the longer research note.

## References

- Jegadeesh, N., and Titman, S. (1993). "Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency." *Journal of Finance*, 48(1), 65-91.
- Blitz, D., Huij, J., and Martens, M. (2011). "Residual Momentum." *Journal of Empirical Finance*, 18(3), 506-521.
- Barroso, P., and Santa-Clara, P. (2015). "Momentum Has Its Moments." *Journal of Financial Economics*, 116(1), 111-120.
- Daniel, K., and Moskowitz, T. J. (2016). "Momentum Crashes." *Journal of Financial Economics*, 122(2), 221-247.
- Corwin, S. A., and Schultz, P. (2012). "A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices." *Journal of Finance*, 67(2), 719-760.
- Bailey, D. H., and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio." *Journal of Portfolio Management*, 40(5), 94-107.
- Harvey, C. R., Liu, Y., and Zhu, H. (2016). "...and the Cross-Section of Expected Returns." *Review of Financial Studies*, 29(1), 5-68.

## License

MIT. See [`LICENSE`](LICENSE).
