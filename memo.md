# Raw, residual, and volatility-managed momentum

## Abstract

This note reports a preregistered comparison of eight momentum strategies on a broad US equity panel. The trial set crosses raw 12-1 and residual momentum with monthly or weekly rebalancing and with or without volatility management. Selection uses five purged walk-forward folds from 2008 through 2016 at `$10M` in assets under management (AUM). Every trial is then reported over the held-out January 2017-April 2026 window with per-name spread, square-root impact, and borrow costs. `raw_scaled_monthly` has the highest mean selection score. Its held-out gross and net annualized Sharpes are 0.483 and -0.021; its Newey-West t-statistic is -0.072. None of the eight trials survives the registered Benjamini-Hochberg (BH) or Benjamini-Yekutieli (BY) correction.

**TODO(Paritosh): interpretation**

## Question and registered hypotheses

The study asks whether raw momentum, residual momentum, or volatility-managed momentum retains positive performance after explicit trading frictions. The hypotheses below reproduce the preregistration verbatim:

- H1: raw 12-1 momentum has positive net Sharpe out of sample.
- H2: residual momentum beats raw momentum on net Sharpe and crash
  drawdown.
- H3: volatility scaling reduces crash drawdowns and raises Sharpe.
- H4: no variant clears both a Newey-West t-statistic above 3 and a
  Deflated Sharpe Ratio above 0.95. This is the expected result.

| Hypothesis | Registered test | Statistic | Supported yes/no |
| --- | --- | --- | :---: |
| H1 | `raw_unscaled_monthly` net Sharpe is positive | -0.028 | No |
| H2 | Residual monthly improves both net Sharpe and worst comparable crash drawdown versus raw monthly | Sharpe -0.197 vs -0.028; drawdown -0.159 vs -0.313 | No |
| H3 | Raw scaled monthly improves both net Sharpe and worst crash drawdown versus raw unscaled monthly | Sharpe -0.021 vs -0.028; drawdown -0.186 vs -0.572 | Yes |
| H4 | Any of eight variants exceeds both registered thresholds | 0 of 8; maximum NW t -0.072, maximum DSR 0.067 | Yes |

The complete design and dated defect corrections are in [`docs/preregistration.md`](docs/preregistration.md).

## Data

### Equity panel

The local equity panel contains 9,062,772 daily rows for 2,554 securities from January 3, 2007 through April 16, 2026. The source universe is the current iShares IWV equity basket, not a point-in-time history of Russell 3000 constituents. Name coverage rises from 1,373 in 2007 to 2,554 in 2026; 2,208 names meet the final-date price and liquidity screen.

The panel builder refuses to publish a trailing date below 99% name coverage. Its data-quality screen records 51 split-boundary flags, 122 spike-and-revert flags, one non-finite-return flag, and 233 additional large-return review rows. Overlap between exclusion rules leaves 172 unique rows whose price fields are set to missing. Every flag is retained in `data/panel_r3000_2007/bad_prints.csv`.

The investability rule requires a reconstructed traded close of at least `$5` and trailing 20-day average dollar volume of at least `$5M`. The `$10` hard-borrow threshold also uses traded close. Split-adjusted close remains the return input. Replacing adjusted-price thresholds changes 125,681 liquid name-days: 118,783 become eligible only under traded prices and 6,898 become eligible only under adjusted prices.

### Survivorship and universe bound

The current-constituent source list creates a combined survivorship and universe-selection problem. A separate artifact compares a current-IWV Up Minus Down (UMD) replica with French UMD. The replica uses monthly 2x3 size and momentum sorts, trailing 20-day average dollar volume as its point-in-time size proxy, a 5% cap for any name within a leg, and next-month holdings.

| Frequency | Overlap | N | Correlation | Replica ann. mean | French ann. mean | Ann. gap | Tracking error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Daily | 2008-02-01 to 2026-04-16 | 4,580 | 0.924 | 0.022 | 0.019 | 0.002 | 0.069 |
| Monthly | 2008-02-29 to 2026-03-31 | 218 | 0.919 | 0.012 | 0.008 | 0.004 | 0.063 |

Source: [`results/published/survivorship_bound.csv`](results/published/survivorship_bound.csv).

![Current-IWV UMD replica and French UMD](results/published/survivorship_bound.png)

**TODO(Paritosh): interpretation**

## Methods

### Signals

Raw momentum is the log adjusted-price return from `t-252` to `t-21`. At a formation date, eligible names with valid signals are ranked cross-sectionally.

Residual momentum is estimated monthly. For each stock, monthly excess returns are regressed on French monthly MKT-RF, SMB, and HML with an intercept. Each residual is a one-step out-of-sample estimate whose coefficients use only preceding months. This differs conservatively from the in-sample residuals in Blitz-Huij-Martens. Each regression uses at most 36 preceding months and requires at least 24 valid observations. A monthly signal sums residuals from `t-11` through `t-1` and divides by their sample standard deviation over that interval. Weekly residual portfolios carry forward the most recently completed monthly signal.

### Portfolios and timing

Each portfolio holds a unit long position in the top decile and a unit short position in the bottom decile. Primary results use equal weights within each leg. Monthly formation uses the last observed trading date of the month; weekly formation uses Friday or the last observed date in a Friday-ending week. A target computed through the close of `t` is traded at that close and earns the close-`t` through close-`t+1` return recorded on `t+1`.

Volatility-managed variants estimate realized strategy volatility from the preceding 126 live daily returns, annualize it with `sqrt(252)`, target 12%, cap the multiplier at 2, and lag that multiplier by one trading day.

### Trading costs

Costs are estimated separately for every name and every change in weight:

- The half-spread is the Corwin-Schultz high-low estimate, floored at zero and averaged over 21 observations.
- Impact is `Y x sigma_i x sqrt(Q_i / ADV_i)`, where `Y = 1` in the primary specification.
- Borrow is 50 basis points annually on ordinary short notional and 300 basis points when ADV is below `$10M` or traded price is below `$10`.
- Daily one-way turnover is `0.5 x sum(abs(delta weight_i))`.

The sensitivity grid crosses spread multipliers in `{0.25, 0.5, 1}`, `Y` in `{0.5, 1, 2}`, and borrow multipliers in `{0.5, 1, 2}` for 27 combinations. The primary spread multiplier remains 1.

### Selection and inference

The selection window is January 2008 through December 2016. Five chronological folds come from the purged walk-forward splitter with a four-week embargo. The score is the arithmetic mean of valid fold-level annualized net Sharpes at `$10M`. Ties follow the fixed trial order.

The initial block from 2008-01-01 through 2009-07-01 is training history and is never scored. It includes the 2009 momentum crash. Because of residual-signal warm-up, each volatility-scaled residual variant has only about 93 live observations in fold 1.

The held-out window has observations through April 16, 2026. Reported statistics are annualized gross and net Sharpe, a 95% asymptotic net-Sharpe interval, Newey-West mean-return t-statistic with lag `floor(4 x (T / 100)^(2 / 9))`, maximum drawdown, average daily one-way turnover, hit rate, Probabilistic Sharpe Ratio against zero, and Deflated Sharpe Ratio with `N = 8`. Two-sided Newey-West p-values receive BH and BY adjustments across the eight trials at a 10% discovery rate.

## Results

### Selection window

| Variant | Full-window daily Sharpe | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean fold Sharpe | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `raw_unscaled_monthly` | -0.053 | -1.462 | -0.596 | 0.320 | -0.461 | -0.921 | -0.624 | No |
| `raw_unscaled_weekly` | -0.082 | -2.387 | -0.966 | -0.073 | -0.696 | -1.093 | -1.043 | No |
| `raw_scaled_monthly` | -0.041 | -0.864 | -0.399 | 0.308 | -0.484 | -0.771 | -0.442 | Yes |
| `raw_scaled_weekly` | -0.064 | -1.690 | -0.707 | -0.072 | -0.687 | -0.923 | -0.816 | No |
| `residual_unscaled_monthly` | -0.081 | -0.844 | -1.003 | -1.004 | -1.733 | -1.599 | -1.237 | No |
| `residual_unscaled_weekly` | -0.085 | -1.361 | -0.953 | -1.187 | -1.769 | -1.522 | -1.358 | No |
| `residual_scaled_monthly` | -0.095 | -3.975 | -1.008 | -1.116 | -1.798 | -1.452 | -1.870 | No |
| `residual_scaled_weekly` | -0.100 | -4.701 | -1.015 | -1.334 | -1.845 | -1.404 | -2.060 | No |

Source: [`results/published/variants_selection.csv`](results/published/variants_selection.csv).

**TODO(Paritosh): interpretation**

### Held-out test window

Each variant has 2,334 live daily observations. Sharpe ratios and confidence limits are annualized. Turnover is average daily one-way turnover.

| Variant | Selected | Gross Sharpe | Net Sharpe | 95% net-Sharpe interval | NW t | Max drawdown | Turnover | Hit rate | PSR | DSR, N=8 | BH | BY |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `raw_unscaled_monthly` | No | 0.351 | -0.028 | [-0.671, 0.615] | -0.095 | -0.554 | 0.029 | 0.542 | 0.466 | 0.064 | No | No |
| `raw_unscaled_weekly` | No | 0.345 | -0.356 | [-0.990, 0.277] | -1.220 | -0.809 | 0.058 | 0.534 | 0.135 | 0.005 | No | No |
| `raw_scaled_monthly` | Yes | 0.483 | -0.021 | [-0.665, 0.623] | -0.072 | -0.245 | 0.020 | 0.541 | 0.474 | 0.067 | No | No |
| `raw_scaled_weekly` | No | 0.539 | -0.312 | [-0.952, 0.327] | -1.058 | -0.453 | 0.035 | 0.534 | 0.169 | 0.008 | No | No |
| `residual_unscaled_monthly` | No | 0.437 | -0.197 | [-0.839, 0.444] | -0.683 | -0.474 | 0.033 | 0.514 | 0.274 | 0.021 | No | No |
| `residual_unscaled_weekly` | No | 0.407 | -0.320 | [-0.959, 0.320] | -1.098 | -0.550 | 0.037 | 0.506 | 0.164 | 0.008 | No | No |
| `residual_scaled_monthly` | No | 0.389 | -0.389 | [-1.028, 0.250] | -1.271 | -0.517 | 0.038 | 0.511 | 0.116 | 0.004 | No | No |
| `residual_scaled_weekly` | No | 0.353 | -0.525 | [-1.161, 0.111] | -1.696 | -0.586 | 0.042 | 0.504 | 0.053 | 0.001 | No | No |

Source: [`results/published/variants_test.csv`](results/published/variants_test.csv).

![Test-window cumulative net returns](results/published/figures/research_cumulative_net.png)

![Test-window net Sharpe intervals](results/published/figures/research_sharpe_ci.png)

**TODO(Paritosh): interpretation**

## Robustness

### Cost sensitivity

The selected variant is evaluated at `$10M` for all 27 spread-impact-borrow combinations. Tables display three decimals; the artifact retains ten significant digits.

| Spread | Impact Y | Borrow | Net Sharpe | Ann. net return | Ann. spread | Ann. impact | Ann. borrow |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.250 | 0.500 | 0.500 | 0.322 | 0.041 | 0.012 | 0.005 | 0.003 |
| 0.250 | 0.500 | 1.000 | 0.296 | 0.038 | 0.012 | 0.005 | 0.007 |
| 0.250 | 0.500 | 2.000 | 0.243 | 0.031 | 0.012 | 0.005 | 0.014 |
| 0.250 | 1.000 | 0.500 | 0.280 | 0.036 | 0.012 | 0.011 | 0.003 |
| 0.250 | 1.000 | 1.000 | 0.254 | 0.033 | 0.012 | 0.011 | 0.007 |
| 0.250 | 1.000 | 2.000 | 0.201 | 0.026 | 0.012 | 0.011 | 0.014 |
| 0.250 | 2.000 | 0.500 | 0.196 | 0.025 | 0.012 | 0.021 | 0.003 |
| 0.250 | 2.000 | 1.000 | 0.170 | 0.022 | 0.012 | 0.021 | 0.007 |
| 0.250 | 2.000 | 2.000 | 0.117 | 0.015 | 0.012 | 0.021 | 0.014 |
| 0.500 | 0.500 | 0.500 | 0.230 | 0.030 | 0.024 | 0.005 | 0.003 |
| 0.500 | 0.500 | 1.000 | 0.204 | 0.026 | 0.024 | 0.005 | 0.007 |
| 0.500 | 0.500 | 2.000 | 0.151 | 0.019 | 0.024 | 0.005 | 0.014 |
| 0.500 | 1.000 | 0.500 | 0.188 | 0.024 | 0.024 | 0.011 | 0.003 |
| 0.500 | 1.000 | 1.000 | 0.162 | 0.021 | 0.024 | 0.011 | 0.007 |
| 0.500 | 1.000 | 2.000 | 0.109 | 0.014 | 0.024 | 0.011 | 0.014 |
| 0.500 | 2.000 | 0.500 | 0.104 | 0.013 | 0.024 | 0.021 | 0.003 |
| 0.500 | 2.000 | 1.000 | 0.078 | 0.010 | 0.024 | 0.021 | 0.007 |
| 0.500 | 2.000 | 2.000 | 0.026 | 0.003 | 0.024 | 0.021 | 0.014 |
| 1.000 | 0.500 | 0.500 | 0.047 | 0.006 | 0.047 | 0.005 | 0.003 |
| 1.000 | 0.500 | 1.000 | 0.020 | 0.003 | 0.047 | 0.005 | 0.007 |
| 1.000 | 0.500 | 2.000 | -0.032 | -0.004 | 0.047 | 0.005 | 0.014 |
| 1.000 | 1.000 | 0.500 | 0.005 | 0.001 | 0.047 | 0.011 | 0.003 |
| 1.000 | 1.000 | 1.000 | -0.021 | -0.003 | 0.047 | 0.011 | 0.007 |
| 1.000 | 1.000 | 2.000 | -0.074 | -0.010 | 0.047 | 0.011 | 0.014 |
| 1.000 | 2.000 | 0.500 | -0.078 | -0.010 | 0.047 | 0.021 | 0.003 |
| 1.000 | 2.000 | 1.000 | -0.104 | -0.013 | 0.047 | 0.021 | 0.007 |
| 1.000 | 2.000 | 2.000 | -0.156 | -0.020 | 0.047 | 0.021 | 0.014 |

Source: [`results/published/costs_sensitivity.csv`](results/published/costs_sensitivity.csv).

### Half-spread and implementation-lag checks

| Variant | Net Sharpe at 0.5 spread | NW t | Max drawdown |
| --- | ---: | ---: | ---: |
| `raw_unscaled_monthly` | 0.097 | 0.333 | -0.455 |
| `raw_unscaled_weekly` | -0.115 | -0.394 | -0.677 |
| `raw_scaled_monthly` | 0.162 | 0.550 | -0.185 |
| `raw_scaled_weekly` | 0.008 | 0.026 | -0.266 |
| `residual_unscaled_monthly` | 0.018 | 0.061 | -0.372 |
| `residual_unscaled_weekly` | -0.072 | -0.248 | -0.424 |
| `residual_scaled_monthly` | -0.116 | -0.380 | -0.399 |
| `residual_scaled_weekly` | -0.219 | -0.709 | -0.444 |

At the primary cost setting, delaying the selected variant's final weights by one additional trading day changes net Sharpe from -0.021 to -0.013, NW t from -0.072 to -0.043, and maximum drawdown from -0.245 to -0.268.

Sources: [`results/published/spread_half_robustness.csv`](results/published/spread_half_robustness.csv) and [`results/published/implementation_lag_robustness.csv`](results/published/implementation_lag_robustness.csv).

### Capacity

The capacity grid contains 41 geometric AUM levels from `$1M` to `$10B`. The artifact reports the portfolio, long leg, and short leg at every level.

| AUM | Ann. gross return | Ann. net return | Net Sharpe | Ann. spread | Ann. impact | Ann. borrow |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $1M | 0.062 | 0.005 | 0.036 | 0.047 | 0.003 | 0.007 |
| $10M | 0.062 | -0.003 | -0.021 | 0.047 | 0.011 | 0.007 |
| $100M | 0.062 | -0.026 | -0.200 | 0.047 | 0.034 | 0.007 |

The bisection results are `$5.523M` for portfolio break-even and `$2.808M` for half of the `$1M` net Sharpe. The long-leg crossings are `$4.614B` and `$1.167B`. The short leg is net negative at `$1M`, so neither crossing is bracketed for that leg.

Source: [`results/published/capacity.csv`](results/published/capacity.csv).

![Square-root-impact capacity](results/published/figures/research_capacity.png)

### Crash windows

| Window | Variant | N | Cumulative net return | Max drawdown |
| --- | --- | ---: | ---: | ---: |
| Mar-May 2009 | `raw_unscaled_monthly` | 63 | -0.525 | -0.572 |
| Mar-May 2009 | `raw_scaled_monthly` | 63 | -0.162 | -0.186 |
| Mar-May 2009 | `residual_unscaled_monthly` | 0 | N/A | N/A |
| Nov 2020 | `raw_unscaled_monthly` | 20 | -0.172 | -0.313 |
| Nov 2020 | `raw_scaled_monthly` | 20 | -0.038 | -0.077 |
| Nov 2020 | `residual_unscaled_monthly` | 20 | -0.025 | -0.068 |
| 2022 | `raw_unscaled_monthly` | 251 | 0.174 | -0.277 |
| 2022 | `raw_scaled_monthly` | 251 | 0.099 | -0.098 |
| 2022 | `residual_unscaled_monthly` | 251 | -0.012 | -0.159 |

The full artifact also reports all three variants on the ten worst daily French WML dates in the test window. Residual momentum has no 2009 observation because the panel does not contain enough prior data for both its regression and residual-aggregation warm-up.

Source: [`results/published/crashes.csv`](results/published/crashes.csv).

![Registered crash windows](results/published/figures/research_crashes.png)

### Value weighting and context zoo

The non-trial value-weighted check applies the selected raw, scaled, monthly specification using trailing 20-day average dollar volume and a 5% name cap. It has 2,334 test observations and net annualized Sharpe 0.332.

The context zoo is corrected separately from the registered momentum trials. `low_volatility` sorts on total volatility, not beta. P-values are two-sided, so a survivor can represent a return significantly opposite the signal's registered sign.

| Context factor | N | Net Sharpe | NW t | Raw p | BH p | BY p | BH | BY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `one_month_reversal` | 2,334 | -1.280 | -4.428 | 0.000 | 0.000 | 0.000 | Yes | Yes |
| `low_volatility` | 2,334 | -0.769 | -2.501 | 0.012 | 0.017 | 0.034 | Yes | Yes |
| `high_52_week` | 2,334 | -0.547 | -1.811 | 0.070 | 0.070 | 0.146 | Yes | No |
| `idiosyncratic_volatility` | 2,334 | -0.873 | -2.814 | 0.005 | 0.010 | 0.020 | Yes | Yes |

Source: [`results/published/zoo.csv`](results/published/zoo.csv) and [`results/published/summary.json`](results/published/summary.json).

**TODO(Paritosh): interpretation**

## Limitations

The current-IWV source universe omits securities that left before the holdings snapshot and includes only names present at that snapshot. The survivorship comparison measures a combined difference and cannot identify a causal adjustment.

Trailing average dollar volume is observable at each formation date and avoids the original current-quantity look-ahead, but it is only a size proxy and not historical market capitalization.

The spread model is inferred from daily high and low prices, while impact uses daily volatility and average dollar volume. Neither captures intraday scheduling, participation constraints, venue fragmentation, crowding, locate availability, or recalls. The hard-to-borrow rule is a proxy rather than a securities-lending history.

The residual signal cannot be evaluated in the March-May 2009 window because a panel beginning in 2007 does not satisfy its combined warm-up. The first residual-scaled selection fold is correspondingly short.

All test results use one historical period and one current-constituent universe. The reported confidence intervals, PSR, DSR, and adjusted p-values quantify selected forms of uncertainty but do not remove data-source, model, or implementation uncertainty.

## Conclusion

The registered workflow produces an eight-row held-out result table, per-name net returns, selection diagnostics, a 27-row cost grid, half-spread and timing checks, leg-level capacity, crash windows, a current-universe bound, and a separately corrected context zoo. The published outputs are deterministic at ten significant digits when the ignored source panel, split cache, and French files are available.

**TODO(Paritosh): interpretation**

## Appendix: negative SUE/Sloan pilot

An earlier bounded pilot combined Standardized Unexpected Earnings and Sloan accruals on 33 large-cap stocks using public earnings and filing data. It was an operational test of point-in-time alignment, preprocessing, portfolio accounting, and real-data failure handling. Its held-out result was negative and is not part of the registered eight-trial momentum study, the headline table, or the current multiple-testing correction. The pilot code and bounded configuration remain in the repository because they exercise the separate fundamentals path.

**TODO(Paritosh): interpretation**

## References

- Jegadeesh, N., and Titman, S. (1993). "Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency." *Journal of Finance*, 48(1), 65-91.
- Blitz, D., Huij, J., and Martens, M. (2011). "Residual Momentum." *Journal of Empirical Finance*, 18(3), 506-521.
- Barroso, P., and Santa-Clara, P. (2015). "Momentum Has Its Moments." *Journal of Financial Economics*, 116(1), 111-120.
- Daniel, K., and Moskowitz, T. J. (2016). "Momentum Crashes." *Journal of Financial Economics*, 122(2), 221-247.
- Corwin, S. A., and Schultz, P. (2012). "A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices." *Journal of Finance*, 67(2), 719-760.
- Bailey, D. H., and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio." *Journal of Portfolio Management*, 40(5), 94-107.
- Harvey, C. R., Liu, Y., and Zhu, H. (2016). "...and the Cross-Section of Expected Returns." *Review of Financial Studies*, 29(1), 5-68.
