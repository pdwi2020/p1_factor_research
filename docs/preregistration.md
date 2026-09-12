# Momentum Variant Study Preregistration

## Research question

In US equities from 2007 through April 2026, how do raw, residual, and
volatility-managed momentum perform after explicit trading costs, a
current-constituent survivorship bound, out-of-sample selection, and
multiple-testing correction?

## Hypotheses

- H1: raw 12-1 momentum has positive net Sharpe out of sample.
- H2: residual momentum beats raw momentum on net Sharpe and crash
  drawdown.
- H3: volatility scaling reduces crash drawdowns and raises Sharpe.
- H4: no variant clears both a Newey-West t-statistic above 3 and a
  Deflated Sharpe Ratio above 0.95. This is the expected result.

## Fixed trial set

The trial count is fixed at eight. It is the Cartesian product of two
signals, two scaling choices, and two rebalance frequencies.

| Trial | Signal | Scaling | Rebalance |
| --- | --- | --- | --- |
| `raw_unscaled_monthly` | Raw 12-1 | None | Monthly |
| `raw_unscaled_weekly` | Raw 12-1 | None | Weekly |
| `raw_scaled_monthly` | Raw 12-1 | Volatility managed | Monthly |
| `raw_scaled_weekly` | Raw 12-1 | Volatility managed | Weekly |
| `residual_unscaled_monthly` | Residual momentum | None | Monthly |
| `residual_unscaled_weekly` | Residual momentum | None | Weekly |
| `residual_scaled_monthly` | Residual momentum | Volatility managed | Monthly |
| `residual_scaled_weekly` | Residual momentum | Volatility managed | Weekly |

Value-weighted portfolio legs are a robustness check and are not additional
trials. The separately reported context zoo is also excluded from the trial
count.

## Data and sample windows

- Price panel: the Phase 3 current-IWV panel from 2007-01-03 through
  2026-04-17.
- Factor data: daily and monthly French research factors and momentum.
- Selection window: 2008-01-01 through 2016-12-31.
- Test window: 2017-01-01 through 2026-04-17.
- Reference AUM for selection and headline tests: `$10,000,000`.
- Annualization: 252 observations for daily metrics and 12 for monthly
  metrics.

The investable set is determined independently on each date. A name must
have an adjusted price of at least `$5` and a trailing 20-observation average
dollar volume of at least `$5,000,000`. The current IWV constituent list is
not treated as point-in-time membership. Its difference from French UMD is
the combined survivorship and universe-bias bound documented in Phase 3.

## Signal definitions and timing

Raw momentum is the log adjusted-price return from `t-252` to `t-21`.

Residual momentum follows a rolling monthly regression for each stock. The
dependent variable is the stock's monthly return less the monthly risk-free
rate. The explanatory variables are the French monthly market excess return,
SMB, and HML factors. Each regression uses at most the trailing 36 months and
requires at least 24 valid months. Each residual is a one-step out-of-sample
estimate: its coefficients use only observations before that residual month.
This is a conservative deviation from Blitz-Huij-Martens, which uses in-sample
residuals from the rolling 36-month regression. The signal is the sum of
residuals from months `t-11` through `t-1`, divided by their sample standard
deviation over the same window. A zero residual standard deviation produces a
missing signal.

Signals computed through the close of date `t` determine target holdings traded
at that close. The return recorded on date `t+1` is the close-to-close return
from `t` through `t+1`, so it uses weights formed at `t`. Monthly rebalances use
the last trading date of each month. Weekly rebalances use Friday, or the last
trading date of that week when Friday is not a trading date. The weekly
residual variant uses the most recently completed monthly residual signal.

## Portfolio construction

At every rebalance, eligible names with valid signals are ranked
cross-sectionally. The primary portfolios are equal-weight long the top
decile and short the bottom decile. Each side has unit notional before any
volatility multiplier, giving zero net exposure and gross exposure of two.
Tied ranks use stable ticker order.

The value-weighted robustness portfolios use the same decile membership and
weight names within each side by the Phase 3 size proxy: current IWV holding
quantity multiplied by the adjusted price on the formation date.

## Volatility management

The unscaled variant's daily gross WML return is the input to its own scale.
Realized volatility is its trailing 126-observation sample standard deviation
multiplied by `sqrt(252)`. The target is 12% annualized volatility and the
multiplier is capped at `2.0`. A scale measured through close `t` first
applies to holdings at close `t+1`. Missing scale estimates produce no scaled
exposure until the 126-observation window is complete.

## Trading costs

Costs are calculated for every name from its own change in portfolio weight.
All thresholds use information available through the formation date.

- Half-spread: the Corwin-Schultz high-low estimator from daily high and low,
  floored at zero, followed by a trailing 21-observation mean. The trading
  charge is absolute weight change multiplied by the estimated half-spread.
- Impact: `Y * sigma_i * sqrt(Q_i / ADV_i)`, where the reference `Y` is
  `1.0`, `sigma_i` is trailing 20-observation daily return volatility,
  `Q_i = AUM * abs(delta weight_i)`, and `ADV_i` is trailing 20-observation
  average dollar volume. The portfolio charge is absolute weight change
  multiplied by this impact rate.
- Borrow: 50 basis points per year on ordinary short notional. The rate is
  300 basis points per year when trailing ADV is below `$10,000,000` or price
  is below `$10`. Borrow is divided by 252 and charged daily on each absolute
  short weight.

Reported turnover is average daily one-way turnover,
`0.5 * sum(abs(delta weight_i))`. Gross returns are before all three charges;
net returns are after them.

The cost sensitivity grid contains 27 combinations: a spread multiplier in
`{0.25, 0.5, 1.0}`, `Y` in `{0.5, 1.0, 2.0}`, and a borrow-rate multiplier in
`{0.5, 1.0, 2.0}`. It is evaluated for the selected variant at `$10,000,000`
over the test window. It is not used for selection, and the primary spread
multiplier remains `1.0`.

## Selection rule

Selection uses five chronological folds from the 2008–2016 window through
the existing purged walk-forward splitter. The embargo is 21 trading
observations, at least four weeks. Each variant is scored by the arithmetic
mean of its valid fold-level annualized net Sharpes at `$10,000,000`. The
highest mean score is selected; ties are resolved by the fixed trial order
above.

All eight variants are reported in the test window. Selection does not remove
the other seven from any table or correction.

## Metrics and inference

Metrics are computed on live observations only.

- Annualized gross and net Sharpe, using zero as the daily benchmark.
- Newey-West mean-return t-statistic with lag
  `floor(4 * (T / 100) ** (2 / 9))`.
- Net maximum drawdown.
- Average daily one-way turnover.
- Net hit rate, defined as the fraction of live net returns above zero.
- Probabilistic Sharpe Ratio against zero.
- Deflated Sharpe Ratio with `N = 8`. The benchmark Sharpe uses the variance
  across the eight full-selection-window per-period Sharpes.
- A positive-threshold flag for Newey-West `t > 3`.
- Two-sided p-values from the Newey-West statistic, followed by
  Benjamini-Hochberg and Benjamini-Yekutieli adjusted p-values across all
  eight test-window trials. The reported discovery threshold is 10%.

The Sharpe figure uses a 95% asymptotic interval. Its standard error uses the
same skewness and raw-kurtosis adjustment as the Probabilistic Sharpe Ratio,
then converts from daily to annualized units.

## Capacity

Capacity is reported for the selected variant as square-root-impact capacity.
The main grid has 41 geometrically spaced AUM values from `$1,000,000` to
`$10,000,000,000`. Each row reports annualized net alpha, net Sharpe, total
cost, long-leg trading cost, short-leg trading cost, and borrow cost.

Break-even AUM is where mean annualized net return reaches zero. The
half-Sharpe AUM is where net Sharpe reaches half its value at `$1,000,000`.
Crossings are refined by bisection within the grid bracket until the AUM
interval is below 1% of its midpoint. If a crossing is not bracketed, its
value is reported as missing rather than extrapolated.

## Crash analysis

The crash table reports cumulative net return and maximum drawdown for
`raw_unscaled_monthly`, `raw_scaled_monthly`, and
`residual_unscaled_monthly` during:

- 2009-03-01 through 2009-05-31;
- 2020-11-01 through 2020-11-30;
- calendar year 2022.

It also reports all three variants on the ten worst daily French WML return
dates in the test window. Those dates are fixed by the external WML series
before inspecting the strategy variants.

## Context zoo

The separate context zoo contains one-month reversal, low volatility,
52-week-high proximity, and idiosyncratic volatility. These are not included
in `N = 8`. Their two-sided Newey-West p-values receive separate BH and BY
adjustments at 10%.

## Fixed outputs

One research run writes the following derived artifacts under
`results/published/`:

- `summary.json`;
- `variants_test.csv`;
- `variants_selection.csv`;
- `spread_half_robustness.csv`;
- `implementation_lag_robustness.csv`;
- `costs_sensitivity.csv`;
- `capacity.csv`;
- `crashes.csv`;
- `zoo.csv`;
- cumulative net returns by variant;
- capacity curve;
- crash panel;
- annualized Sharpe with confidence intervals.

Figures must read the saved artifacts and must not contain hard-coded result
annotations.

The separate 2024--2026 baseline report writes to
`results/published/baseline_2024_2026/`; it cannot overwrite this study's
`summary.json`.

## Amendments after the first run

These dated amendments correct implementation or input defects without changing
the registered trials, sample windows, metrics, or primary cost parameters. The
original outputs remain available in repository history.

### 2026-09-12: incomplete final panel date

The first run included April 17, 2026 even though the panel contained only 2,416
of 2,554 names on that date and several observations used inconsistent split
bases. The corrected local panel ends on April 16, the last date with complete
coverage. The panel builder now excludes trailing dates below 99% name coverage.

| Statistic | First run | Final date removed |
| --- | ---: | ---: |
| Selected net Sharpe | 0.060 | 0.037 |
| Selected Newey-West t-statistic | 0.20 | 0.13 |
| Raw unscaled monthly net Sharpe | 0.046 | 0.020 |
| Value-weighted check net Sharpe | 0.473 | 0.386 |
| Daily survivorship-bound annualized gap | 0.62% | 0.30% |

### 2026-09-12: bad-print screening

The panel now excludes price fields on rows identified as split-boundary
mismatches, one-day spikes that reverse on the next observation, or non-finite
returns. It retains but lists other returns above 100% for review. On the panel
ending April 16, this identified 51 split-boundary rows, 122 spike-and-revert
flags, one non-finite return, and 233 additional review rows. There are 172
unique excluded rows because one observation meets two exclusion rules.

| Statistic | Final date removed | Bad prints excluded |
| --- | ---: | ---: |
| Selected net Sharpe | 0.037 | 0.026 |
| Selected Newey-West t-statistic | 0.13 | 0.09 |
| Raw unscaled monthly net Sharpe | 0.020 | 0.011 |
| Value-weighted check net Sharpe | 0.386 | 0.375 |
| Daily survivorship-bound annualized gap | 0.30% | 0.00% |

### 2026-09-12: traded-price thresholds

The first run applied the `$5` eligibility threshold and `$10` hard-borrow
threshold to split-adjusted closes. That uses information from later splits.
The corrected implementation reconstructs each traded close from cached split
histories, uses it for price thresholds and dollar volume, and keeps adjusted
closes for returns. This changes 125,681 liquid name-days: 118,783 become
eligible only under the traded-price rule and 6,898 become ineligible.

| Statistic | Bad prints excluded | Traded prices used |
| --- | ---: | ---: |
| Selected net Sharpe | 0.026 | -0.021 |
| Selected Newey-West t-statistic | 0.09 | -0.07 |
| Raw unscaled monthly net Sharpe | 0.011 | -0.028 |
| Value-weighted check net Sharpe | 0.375 | 0.329 |
| Daily survivorship-bound annualized gap | 0.00% | 0.19% |

### 2026-09-12: point-in-time size proxy

The first run multiplied historical adjusted prices by current fund holding
quantities. That made heavily diluted and reverse-split names dominate some
historical portfolio legs. The corrected robustness portfolios use trailing
20-day average dollar volume as the point-in-time size proxy and limit each
name to 5% of its leg. From 2009 onward, the largest absolute weight in any of
the four UMD sort legs is 2.5% of the combined portfolio.

| Statistic | Traded prices used | Size proxy corrected |
| --- | ---: | ---: |
| Selected net Sharpe | -0.021 | -0.021 |
| Selected Newey-West t-statistic | -0.07 | -0.07 |
| Raw unscaled monthly net Sharpe | -0.028 | -0.028 |
| Value-weighted check net Sharpe | 0.329 | 0.332 |
| Daily survivorship-bound annualized gap | 0.19% | 0.23% |

### 2026-09-12: residual-signal timing

The first run shifted the 11-month residual aggregation by two full months, so
its formation window was one month older than the raw 12-1 signal. The corrected
signal shifts by one month and uses residuals `t-11` through `t-1`. Each residual
remains a one-step out-of-sample estimate using coefficients fitted only through
the preceding month.

| Statistic | Size proxy corrected | Residual timing corrected |
| --- | ---: | ---: |
| Selected net Sharpe | -0.021 | -0.021 |
| Selected Newey-West t-statistic | -0.07 | -0.07 |
| Raw unscaled monthly net Sharpe | -0.028 | -0.028 |
| Residual unscaled monthly net Sharpe | -0.158 | -0.197 |
| Value-weighted check net Sharpe | 0.332 | 0.332 |
| Daily survivorship-bound annualized gap | 0.23% | 0.23% |

### 2026-09-12: spread sensitivity

The first run varied impact and borrow assumptions while holding the estimated
half-spread fixed. The sensitivity grid now also evaluates spread multipliers
of 0.25, 0.5, and 1.0, producing 27 combinations. A separate table reports all
eight registered variants at a 0.5 spread multiplier. The primary specification
remains unchanged at a multiplier of 1.0.

| Selected-variant statistic | Primary spread | Half spread |
| --- | ---: | ---: |
| Net Sharpe | -0.021 | 0.162 |
| Newey-West t-statistic | -0.072 | 0.550 |
| Annualized spread cost | 0.047 | 0.024 |

### 2026-09-12: execution timing wording and robustness

The first run described close-`t` target weights as though they were set at the
close of `t+1`. The implementation actually applies those weights to the
close-`t` through close-`t+1` return, which is recorded on `t+1`; the timing
description now states that convention directly. A separate robustness row
recalculates the selected variant after delaying its final weights by one
additional trading day.

| Selected-variant statistic | Close-`t` execution | Extra-day delay |
| --- | ---: | ---: |
| Net Sharpe | -0.021 | -0.013 |
| Newey-West t-statistic | -0.072 | -0.043 |
| Maximum drawdown | -0.245 | -0.268 |

### 2026-09-12: artifact isolation and numeric precision

The first run placed four 2024--2026 baseline tables beside the extended
study outputs, and the baseline command could overwrite the study summary.
Those tables and all future baseline outputs now live under
`baseline_2024_2026/`. Published CSV and JSON floats are serialized at ten
significant digits to remove platform-level differences near machine
precision. This output-only correction does not change the calculated values.

| Statistic | Before isolation | After isolation |
| --- | ---: | ---: |
| Selected net Sharpe | -0.021 | -0.021 |
| Selected Newey-West t-statistic | -0.072 | -0.072 |
| Raw unscaled monthly net Sharpe | -0.028 | -0.028 |
| Residual unscaled monthly net Sharpe | -0.197 | -0.197 |

### 2026-09-12: dollar-volume basis

The traded-price correction also multiplied the reconstructed traded close by
vendor volume. Vendor volume is split-adjusted, so that product overstated
dollar volume by every later forward split and understated it by every later
reverse split. For example, NVDA's mean daily dollar volume in June 2010 was
computed as $7,234M, against $181M actually traded. Dollar volume now
multiplies the split-adjusted close by the split-adjusted volume, which equals
traded dollar volume on every date. Traded closes remain the input for the `$5`
and `$10` price thresholds. The correction changes the `$5M` liquidity decision
on 157,508 panel name-days, or 1.7% of the panel.

| Statistic | Traded-close dollar volume | Split-invariant dollar volume |
| --- | ---: | ---: |
| Selected net Sharpe | -0.021 | 0.003 |
| Selected Newey-West t-statistic | -0.07 | 0.01 |
| Raw unscaled monthly net Sharpe | -0.028 | -0.015 |
| Dollar-volume-weighted check net Sharpe | 0.332 | 0.263 |
| Portfolio break-even AUM | $5.52M | $10.63M |
| Daily survivorship-bound annualized gap | 0.23% | -0.05% |

### 2026-09-12: split evidence for split-boundary exclusions

The bad-print screen treated any day whose price factor and volume ratio
mirrored each other as a split-basis error. Crash days with a volume spike
share that signature, so the screen deleted genuine moves such as AIG on
2008-09-15, several energy names on 2020-03-09, GME on 2021-02-02, and WAL on
2023-03-13. Setting a row to missing removes both that day's return and the
next day's return. A mirrored jump is now excluded only when the cached split
history lists a split for the name within five observations or the price
factor is within 3% of a standard split ratio. The screen runs in the split
step, which reads the builder's unscreened panel, so repeated runs give the
same result. The panel was rebuilt offline from the cached downloads and the
saved universe. It has the same 2,554 names and 9,062,772 rows, and only the
36 released rows changed. Fourteen split-boundary rows remain excluded. The 36
released rows are listed as `large_move_review`; five of them rebound by more
than 50% on the next day, and one of those five, TPC on 2020-03-17, was
investable.

| Statistic | Split-invariant dollar volume | Split evidence required |
| --- | ---: | ---: |
| Selected net Sharpe | 0.003 | 0.012 |
| Selected Newey-West t-statistic | 0.01 | 0.04 |
| Raw unscaled monthly net Sharpe | -0.015 | -0.008 |
| Dollar-volume-weighted check net Sharpe | 0.263 | 0.273 |
| Portfolio break-even AUM | $10.63M | $12.91M |
| Daily survivorship-bound annualized gap | -0.05% | 0.10% |

### 2026-09-12: operational hypothesis tests and check naming

The preregistration stated H1-H4 but did not define how each would be tested.
The README and memo tables therefore apply operational tests that were written
after the first run, and they label the column accordingly. H3 is evaluated on
all four scaled and unscaled pairs for net Sharpe, and on the raw monthly pair
for crash drawdown because the registered crash windows cover only that pair.
Scaling lowered the worst registered crash drawdown from -0.586 to -0.185 and
raised net Sharpe for both raw pairs, but it lowered net Sharpe for both
residual pairs, so H3 is reported as partly supported. The robustness check
that weights legs by trailing dollar volume is now called the
dollar-volume-weighted check, and its summary key is
`dollar_volume_weighted_robustness`. These changes affect labels and reporting
only; no calculation changed.

| Net Sharpe pair | Unscaled | Scaled |
| --- | ---: | ---: |
| Raw monthly | -0.008 | 0.012 |
| Raw weekly | -0.340 | -0.288 |
| Residual monthly | -0.202 | -0.389 |
| Residual weekly | -0.335 | -0.543 |
