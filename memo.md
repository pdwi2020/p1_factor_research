# Raw, residual, and volatility-managed momentum

## Abstract

This note reports a preregistered comparison of eight momentum strategies on a broad US equity panel. The trial set crosses raw 12-1 and residual momentum with monthly or weekly rebalancing and with or without volatility management. Selection uses five purged walk-forward folds from 2008 through 2016 at `$10M` in assets under management (AUM). Every trial is then reported over the held-out January 2017-April 2026 window with per-name spread, square-root impact, and borrow costs. `raw_scaled_monthly` has the highest mean selection score. Its held-out gross and net annualized Sharpes are 0.518 and 0.012; its Newey-West t-statistic is 0.039. None of the eight trials survives the registered Benjamini-Hochberg (BH) or Benjamini-Yekutieli (BY) correction.

Momentum still orders US stocks by future return before costs: every variant earns a positive gross Sharpe ratio, between 0.33 and 0.57, over 2017-2026. That premium does not survive implementation. At `$10M`, estimated spread, impact, and borrow charges of about 6.5% a year absorb almost all of the selected variant's 6.6% gross return, and every net-Sharpe interval spans zero. Under the primary cost model, none of these designs is a tradable strategy in this universe and period. The conclusion depends most on the spread estimate: with half the estimated spread, the selected variant's net Sharpe rises to 0.195, still with a Newey-West t-statistic below one.

## Question and registered hypotheses

The study asks whether raw momentum, residual momentum, or volatility-managed momentum retains positive performance after explicit trading frictions. The hypotheses below reproduce the preregistration verbatim:

- H1: raw 12-1 momentum has positive net Sharpe out of sample.
- H2: residual momentum beats raw momentum on net Sharpe and crash
  drawdown.
- H3: volatility scaling reduces crash drawdowns and raises Sharpe.
- H4: no variant clears both a Newey-West t-statistic above 3 and a
  Deflated Sharpe Ratio above 0.95. This is the expected result.

The preregistration did not define operational tests for these hypotheses. The tests in the table were defined after the first run and are recorded as an amendment.

| Hypothesis | Test applied (defined after the run) | Statistic | Supported |
| --- | --- | --- | :---: |
| H1 | `raw_unscaled_monthly` net Sharpe is positive | -0.008 | No |
| H2 | Residual monthly improves both net Sharpe and worst comparable crash drawdown versus raw monthly | Sharpe -0.202 vs -0.008; drawdown -0.159 vs -0.315 | No |
| H3 | Scaling lowers the worst registered crash drawdown and raises net Sharpe for every signal and frequency | Raw monthly drawdown -0.185 vs -0.586. Net Sharpe, scaled vs unscaled: raw monthly 0.012 vs -0.008, raw weekly -0.288 vs -0.340, residual monthly -0.389 vs -0.202, residual weekly -0.543 vs -0.335 | Partly |
| H4 | Any of eight variants exceeds both registered thresholds | 0 of 8; maximum NW t 0.039, maximum DSR 0.075 | Yes |

The registered crash windows cover only the raw monthly scaled and unscaled pair, so the drawdown part of H3 is evaluated on that pair alone.

The complete design and dated defect corrections are in [`docs/preregistration.md`](docs/preregistration.md).

## Data

### Equity panel

The local equity panel contains 9,062,772 daily rows for 2,554 securities from January 3, 2007 through April 16, 2026. The source universe is the current iShares IWV equity basket, not a point-in-time history of Russell 3000 constituents. Name coverage rises from 1,373 in 2007 to 2,554 in 2026; 2,207 names meet the final-date price and liquidity screen.

The panel builder refuses to publish a trailing date below 99% name coverage. The split step then screens the panel for bad prints. It records 14 split-boundary flags, 122 spike-and-revert flags, and one non-finite-return flag, which set price fields to missing on 136 unique rows. A day whose price and volume jumps mirror each other counts as a split-boundary error only when the cached split history lists a split within five observations or the price factor is within 3% of a standard split ratio. The other 36 such days are kept as `large_move_review` rows, and 233 further large positive returns are listed for review. Every flag is retained in `data/panel_r3000_2007/bad_prints.csv`.

The investability rule requires a reconstructed traded close of at least `$5` and trailing 20-day average dollar volume of at least `$5M`. The `$10` hard-borrow threshold also uses traded close. Dollar volume is the split-adjusted close times split-adjusted volume, which equals traded dollar volume on every date. Split-adjusted close remains the return input. Replacing adjusted-price thresholds changes 135,385 liquid name-days: 97,960 become eligible only under traded prices and 37,425 become eligible only under adjusted prices.

### Survivorship and universe bound

The current-constituent source list creates a combined survivorship and universe-selection problem. A separate artifact compares a current-IWV Up Minus Down (UMD) replica with French UMD. The replica uses monthly 2x3 size and momentum sorts, trailing 20-day average dollar volume as its point-in-time size proxy, a 5% cap for any name within a leg, and next-month holdings.

| Frequency | Overlap | N | Correlation | Replica ann. mean | French ann. mean | Ann. gap | Tracking error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Daily | 2008-02-01 to 2026-04-16 | 4,580 | 0.939 | 0.020 | 0.019 | 0.001 | 0.062 |
| Monthly | 2008-02-29 to 2026-03-31 | 218 | 0.934 | 0.011 | 0.008 | 0.003 | 0.057 |

Source: [`results/published/survivorship_bound.csv`](results/published/survivorship_bound.csv).

![Current-IWV UMD replica and French UMD](results/published/survivorship_bound.png)

The replica tracks French UMD closely, with a daily correlation of 0.94, a tracking error of 6.2% a year, and a mean gap of 0.1% a year. For a value-weighted momentum factor, the combined effect of using today's constituents and a different universe is therefore small relative to the factor's own volatility. That does not make the equal-weighted deciles in the main study unbiased. They give small names the same weight as large ones, and delistings concentrate among small names, so this gap probably understates the survivorship effect on the headline results. The direction of that effect is also unclear, because the panel misses both past losers that later failed and past winners that later collapsed.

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
- Impact is `Y x sigma_i x sqrt(Q_i / ADV_i)`, where `Y = 1` in the primary specification and `ADV_i` is trailing 20-day average dollar volume.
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
| `raw_unscaled_monthly` | -0.048 | -1.317 | -0.442 | 0.335 | -0.275 | -0.886 | -0.517 | No |
| `raw_unscaled_weekly` | -0.079 | -2.320 | -0.883 | -0.011 | -0.635 | -0.982 | -0.966 | No |
| `raw_scaled_monthly` | -0.036 | -0.740 | -0.256 | 0.333 | -0.313 | -0.768 | -0.349 | Yes |
| `raw_scaled_weekly` | -0.061 | -1.652 | -0.617 | -0.001 | -0.616 | -0.846 | -0.746 | No |
| `residual_unscaled_monthly` | -0.077 | -0.653 | -0.962 | -0.874 | -1.741 | -1.501 | -1.146 | No |
| `residual_unscaled_weekly` | -0.080 | -1.192 | -0.908 | -1.058 | -1.824 | -1.408 | -1.278 | No |
| `residual_scaled_monthly` | -0.091 | -3.970 | -1.002 | -0.985 | -1.810 | -1.350 | -1.823 | No |
| `residual_scaled_weekly` | -0.096 | -4.822 | -1.017 | -1.194 | -1.892 | -1.264 | -2.038 | No |

Source: [`results/published/variants_selection.csv`](results/published/variants_selection.csv).

Every variant lost money after costs over 2008-2016 as a whole, and only the two raw monthly variants had a profitable fold (fold 3, mid-2012 through 2013). Selection therefore picked the least unprofitable design, not a profitable one. `raw_scaled_monthly` ranked first because scaling cut its losses in the weakest folds, which fits Barroso and Santa-Clara's evidence that volatility management tames momentum's worst periods. Weekly rebalancing did worse than monthly rebalancing in all four pairs, as higher turnover would predict under per-name costs; in the test window, raw weekly portfolios trade twice as much as raw monthly ones. The very negative fold-1 scores of the scaled residual variants rest on about 93 live days and carry little information.

### Held-out test window

Each variant has 2,334 live daily observations. Sharpe ratios and confidence limits are annualized. Turnover is average daily one-way turnover.

| Variant | Selected | Gross Sharpe | Net Sharpe | 95% net-Sharpe interval | NW t | Max drawdown | Turnover | Hit rate | PSR | DSR, N=8 | BH | BY |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `raw_unscaled_monthly` | No | 0.373 | -0.008 | [-0.652, 0.636] | -0.026 | -0.546 | 0.029 | 0.544 | 0.491 | 0.067 | No | No |
| `raw_unscaled_weekly` | No | 0.365 | -0.340 | [-0.975, 0.294] | -1.166 | -0.804 | 0.058 | 0.533 | 0.146 | 0.005 | No | No |
| `raw_scaled_monthly` | Yes | 0.518 | 0.012 | [-0.633, 0.656] | 0.039 | -0.234 | 0.020 | 0.542 | 0.514 | 0.075 | No | No |
| `raw_scaled_weekly` | No | 0.568 | -0.288 | [-0.928, 0.352] | -0.974 | -0.440 | 0.035 | 0.532 | 0.189 | 0.009 | No | No |
| `residual_unscaled_monthly` | No | 0.432 | -0.202 | [-0.843, 0.439] | -0.698 | -0.479 | 0.033 | 0.515 | 0.269 | 0.018 | No | No |
| `residual_unscaled_weekly` | No | 0.391 | -0.335 | [-0.975, 0.304] | -1.151 | -0.554 | 0.037 | 0.509 | 0.152 | 0.006 | No | No |
| `residual_scaled_monthly` | No | 0.388 | -0.389 | [-1.028, 0.249] | -1.269 | -0.518 | 0.038 | 0.515 | 0.116 | 0.004 | No | No |
| `residual_scaled_weekly` | No | 0.331 | -0.543 | [-1.179, 0.092] | -1.752 | -0.589 | 0.042 | 0.508 | 0.047 | 0.001 | No | No |

Source: [`results/published/variants_test.csv`](results/published/variants_test.csv).

![Test-window cumulative net returns](results/published/figures/research_cumulative_net.png)

![Test-window net Sharpe intervals](results/published/figures/research_sharpe_ci.png)

Out of sample the pattern repeats. Gross Sharpe ratios range from 0.33 to 0.57, but net Sharpe ratios run from 0.012 for the selected variant down to -0.543, and each 95% interval is about 1.3 Sharpe units wide, far wider than the gaps between variants. The selected variant ends the window slightly below its starting value despite a positive net Sharpe, because its net return of about 0.1% a year is smaller than the drag from its volatility. Volatility scaling improves the raw signal's net Sharpe, t-statistic, and drawdown at both frequencies, and it cuts the monthly variant's maximum drawdown from 55% to 23%. Residual momentum does not deliver the gains reported by Blitz, Huij, and Martens. Its unscaled monthly version earns a higher gross Sharpe than raw momentum, 0.432 against 0.373, but a much lower net Sharpe, -0.202 against -0.008, and residual momentum trails raw momentum after costs in three of the four pairings. Two design differences may contribute: the residuals here are estimated out of sample, and every result is net of per-name costs.

## Robustness

### Cost sensitivity

The selected variant is evaluated at `$10M` for all 27 spread-impact-borrow combinations. Tables display three decimals; the artifact retains ten significant digits.

| Spread | Impact Y | Borrow | Net Sharpe | Ann. net return | Ann. spread | Ann. impact | Ann. borrow |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.250 | 0.500 | 0.500 | 0.356 | 0.046 | 0.012 | 0.005 | 0.003 |
| 0.250 | 0.500 | 1.000 | 0.330 | 0.042 | 0.012 | 0.005 | 0.007 |
| 0.250 | 0.500 | 2.000 | 0.276 | 0.035 | 0.012 | 0.005 | 0.014 |
| 0.250 | 1.000 | 0.500 | 0.314 | 0.040 | 0.012 | 0.011 | 0.003 |
| 0.250 | 1.000 | 1.000 | 0.287 | 0.037 | 0.012 | 0.011 | 0.007 |
| 0.250 | 1.000 | 2.000 | 0.234 | 0.030 | 0.012 | 0.011 | 0.014 |
| 0.250 | 2.000 | 0.500 | 0.229 | 0.029 | 0.012 | 0.022 | 0.003 |
| 0.250 | 2.000 | 1.000 | 0.202 | 0.026 | 0.012 | 0.022 | 0.007 |
| 0.250 | 2.000 | 2.000 | 0.149 | 0.019 | 0.012 | 0.022 | 0.014 |
| 0.500 | 0.500 | 0.500 | 0.264 | 0.034 | 0.024 | 0.005 | 0.003 |
| 0.500 | 0.500 | 1.000 | 0.237 | 0.030 | 0.024 | 0.005 | 0.007 |
| 0.500 | 0.500 | 2.000 | 0.184 | 0.024 | 0.024 | 0.005 | 0.014 |
| 0.500 | 1.000 | 0.500 | 0.222 | 0.028 | 0.024 | 0.011 | 0.003 |
| 0.500 | 1.000 | 1.000 | 0.195 | 0.025 | 0.024 | 0.011 | 0.007 |
| 0.500 | 1.000 | 2.000 | 0.142 | 0.018 | 0.024 | 0.011 | 0.014 |
| 0.500 | 2.000 | 0.500 | 0.137 | 0.018 | 0.024 | 0.022 | 0.003 |
| 0.500 | 2.000 | 1.000 | 0.110 | 0.014 | 0.024 | 0.022 | 0.007 |
| 0.500 | 2.000 | 2.000 | 0.057 | 0.007 | 0.024 | 0.022 | 0.014 |
| 1.000 | 0.500 | 0.500 | 0.080 | 0.010 | 0.047 | 0.005 | 0.003 |
| 1.000 | 0.500 | 1.000 | 0.054 | 0.007 | 0.047 | 0.005 | 0.007 |
| 1.000 | 0.500 | 2.000 | 0.001 | 0.000 | 0.047 | 0.005 | 0.014 |
| 1.000 | 1.000 | 0.500 | 0.038 | 0.005 | 0.047 | 0.011 | 0.003 |
| 1.000 | 1.000 | 1.000 | 0.012 | 0.001 | 0.047 | 0.011 | 0.007 |
| 1.000 | 1.000 | 2.000 | -0.041 | -0.005 | 0.047 | 0.011 | 0.014 |
| 1.000 | 2.000 | 0.500 | -0.046 | -0.006 | 0.047 | 0.022 | 0.003 |
| 1.000 | 2.000 | 1.000 | -0.072 | -0.009 | 0.047 | 0.022 | 0.007 |
| 1.000 | 2.000 | 2.000 | -0.125 | -0.016 | 0.047 | 0.022 | 0.014 |

Source: [`results/published/costs_sensitivity.csv`](results/published/costs_sensitivity.csv).

### Half-spread and implementation-lag checks

| Variant | Net Sharpe at 0.5 spread | NW t | Max drawdown |
| --- | ---: | ---: | ---: |
| `raw_unscaled_monthly` | 0.118 | 0.402 | -0.462 |
| `raw_unscaled_weekly` | -0.098 | -0.336 | -0.671 |
| `raw_scaled_monthly` | 0.195 | 0.658 | -0.180 |
| `raw_scaled_weekly` | 0.033 | 0.111 | -0.257 |
| `residual_unscaled_monthly` | 0.012 | 0.043 | -0.375 |
| `residual_unscaled_weekly` | -0.089 | -0.305 | -0.423 |
| `residual_scaled_monthly` | -0.118 | -0.383 | -0.401 |
| `residual_scaled_weekly` | -0.239 | -0.772 | -0.440 |

At the primary cost setting, delaying the selected variant's final weights by one additional trading day changes net Sharpe from 0.012 to 0.028, NW t from 0.039 to 0.092, and maximum drawdown from -0.234 to -0.258.

Sources: [`results/published/spread_half_robustness.csv`](results/published/spread_half_robustness.csv) and [`results/published/implementation_lag_robustness.csv`](results/published/implementation_lag_robustness.csv).

### Capacity

The capacity grid contains 41 geometric AUM levels from `$1M` to `$10B`. The artifact reports the portfolio, long leg, and short leg at every level.

| AUM | Ann. gross return | Ann. net return | Net Sharpe | Ann. spread | Ann. impact | Ann. borrow |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $1M | 0.066 | 0.009 | 0.069 | 0.047 | 0.003 | 0.007 |
| $10M | 0.066 | 0.001 | 0.012 | 0.047 | 0.011 | 0.007 |
| $100M | 0.066 | -0.022 | -0.169 | 0.047 | 0.034 | 0.007 |

The bisection results are `$12.91M` for portfolio break-even and `$5.29M` for half of the `$1M` net Sharpe. The long-leg crossings are `$4.263B` and `$1.086B`. The short leg is net negative at `$1M`, so neither crossing is bracketed for that leg.

Source: [`results/published/capacity.csv`](results/published/capacity.csv).

![Square-root-impact capacity](results/published/figures/research_capacity.png)

### Crash windows

| Window | Variant | N | Cumulative net return | Max drawdown |
| --- | --- | ---: | ---: | ---: |
| Mar-May 2009 | `raw_unscaled_monthly` | 63 | -0.536 | -0.586 |
| Mar-May 2009 | `raw_scaled_monthly` | 63 | -0.160 | -0.185 |
| Mar-May 2009 | `residual_unscaled_monthly` | 0 | N/A | N/A |
| Nov 2020 | `raw_unscaled_monthly` | 20 | -0.176 | -0.315 |
| Nov 2020 | `raw_scaled_monthly` | 20 | -0.039 | -0.078 |
| Nov 2020 | `residual_unscaled_monthly` | 20 | -0.026 | -0.069 |
| 2022 | `raw_unscaled_monthly` | 251 | 0.196 | -0.279 |
| 2022 | `raw_scaled_monthly` | 251 | 0.107 | -0.097 |
| 2022 | `residual_unscaled_monthly` | 251 | -0.008 | -0.159 |

The full artifact also reports all three variants on the ten worst daily French WML dates in the test window. Residual momentum has no 2009 observation because the panel does not contain enough prior data for both its regression and residual-aggregation warm-up.

Source: [`results/published/crashes.csv`](results/published/crashes.csv).

![Registered crash windows](results/published/figures/research_crashes.png)

### Dollar-volume weighting and context zoo

The non-trial dollar-volume-weighted check applies the selected raw, scaled, monthly specification with legs weighted by trailing 20-day average dollar volume and a 5% name cap. It has 2,334 test observations and net annualized Sharpe 0.273.

The context zoo is corrected separately from the registered momentum trials. `low_volatility` sorts on total volatility, not beta. P-values are two-sided, so a survivor can represent a return significantly opposite the signal's registered sign.

| Context factor | N | Net Sharpe | NW t | Raw p | BH p | BY p | BH | BY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `one_month_reversal` | 2,334 | -1.291 | -4.462 | 0.000 | 0.000 | 0.000 | Yes | Yes |
| `low_volatility` | 2,334 | -0.730 | -2.364 | 0.018 | 0.024 | 0.050 | Yes | Yes |
| `high_52_week` | 2,334 | -0.515 | -1.692 | 0.091 | 0.091 | 0.189 | Yes | No |
| `idiosyncratic_volatility` | 2,334 | -0.838 | -2.690 | 0.007 | 0.014 | 0.030 | Yes | Yes |

Source: [`results/published/zoo.csv`](results/published/zoo.csv) and [`results/published/summary.json`](results/published/summary.json).

Weighting the selected specification by trailing dollar volume raises its net Sharpe from 0.012 to 0.273. The check does not separate gross returns from costs, but liquid names have narrower estimated spreads and smaller impact, so lower costs are the likely source of much of the gain. If a tradable version of this strategy exists, it probably lives in the more liquid part of the universe. The check is not a registered trial and is not corrected for multiple testing, so it is a lead for a new preregistered study rather than a finding. None of the context factors earns a positive net return. Short-term reversal loses the most, as expected for a high-turnover signal under per-name costs, and the low-volatility and low-idiosyncratic-volatility portfolios also lose money after costs over this window.

## Limitations

The current-IWV source universe omits securities that left before the holdings snapshot and includes only names present at that snapshot. The survivorship comparison measures a combined difference and cannot identify a causal adjustment.

Trailing average dollar volume is observable at each formation date and avoids the original current-quantity look-ahead, but it is only a size proxy and not historical market capitalization.

The bad-print screen keeps a mirrored price and volume jump unless a split is listed for the name or the price factor is a standard split ratio. Five of the 36 kept days rebound by more than 50% on the next day, and one of them, TPC on 2020-03-17, was investable.

The spread model is inferred from daily high and low prices, while impact uses daily volatility and average dollar volume. Neither captures intraday order scheduling, participation constraints, venue fragmentation, crowding, locate availability, or recalls. The hard-to-borrow rule is a proxy rather than a securities-lending history.

The residual signal cannot be evaluated in the March-May 2009 window because a panel beginning in 2007 does not satisfy its combined warm-up. The first residual-scaled selection fold is correspondingly short.

All test results use one historical period and one current-constituent universe. The reported confidence intervals, PSR, DSR, and adjusted p-values quantify selected forms of uncertainty but do not remove data-source, model, or implementation uncertainty.

## Conclusion

The registered workflow produces an eight-row held-out result table, per-name net returns, selection diagnostics, a 27-row cost grid, half-spread and timing checks, leg-level capacity, crash windows, a current-universe bound, and a separately corrected context zoo. The published outputs are deterministic at ten significant digits when the ignored source panel, split cache, and French files are available.

The main finding is negative and specific. Before costs, momentum still sorts US stocks by future return. After realistic per-name costs at `$10M`, no monthly or weekly decile design earns a reliable return in this universe over 2017-2026, and neither residualizing the signal nor scaling it by volatility changes that at conventional significance levels. Volatility scaling is still worth keeping: it cut the loss in the 2009 momentum crash from 54% to 16% and the test-window maximum drawdown from 55% to 23%, without lowering net Sharpe. The result is most sensitive to the spread model, which is both the largest cost and the least certain input. The most useful next steps are a point-in-time universe that includes delisted names, an independent check of the spread estimates against quoted spreads for a sample of names, and a preregistered liquidity-weighted design.

## Appendix: negative SUE/Sloan pilot

An earlier bounded pilot combined Standardized Unexpected Earnings and Sloan accruals on 33 large-cap stocks using public earnings and filing data. It was an operational test of point-in-time alignment, preprocessing, portfolio accounting, and real-data failure handling. Its held-out result was negative and is not part of the registered eight-trial momentum study, the headline table, or the current multiple-testing correction. The pilot code and bounded configuration remain in the repository because they exercise the separate fundamentals path.

A 33-stock sample is far too small to detect an earnings-drift or accruals premium of plausible size, so the negative held-out result says little about either anomaly. The pilot's value was in exercising the point-in-time filing data path and the failure handling on real data.

## References

- Jegadeesh, N., and Titman, S. (1993). "Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency." *Journal of Finance*, 48(1), 65-91.
- Blitz, D., Huij, J., and Martens, M. (2011). "Residual Momentum." *Journal of Empirical Finance*, 18(3), 506-521.
- Barroso, P., and Santa-Clara, P. (2015). "Momentum Has Its Moments." *Journal of Financial Economics*, 116(1), 111-120.
- Daniel, K., and Moskowitz, T. J. (2016). "Momentum Crashes." *Journal of Financial Economics*, 122(2), 221-247.
- Corwin, S. A., and Schultz, P. (2012). "A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices." *Journal of Finance*, 67(2), 719-760.
- Bailey, D. H., and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio." *Journal of Portfolio Management*, 40(5), 94-107.
- Harvey, C. R., Liu, Y., and Zhu, H. (2016). "...and the Cross-Section of Expected Returns." *Review of Financial Studies*, 29(1), 5-68.
