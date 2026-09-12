# Raw, residual, and volatility-managed momentum

## Abstract

This note reports a preregistered comparison of eight momentum strategies on a broad US equity panel. The trial set crosses raw 12–1 and residual momentum with monthly or weekly rebalancing and with or without volatility management. Selection uses five purged walk-forward folds from 2008 through 2016 at `$10M` in assets under management (AUM). Every trial is then reported over the held-out January 2017–April 2026 window with per-name spread, square-root impact, and borrow costs. `raw_scaled_monthly` has the highest mean selection score. Its held-out gross and net annualized Sharpes are `0.577135` and `0.059822`; its Newey–West t-statistic is `0.200849`. None of the eight trials survives the registered Benjamini–Hochberg (BH) or Benjamini–Yekutieli (BY) correction.

**TODO(Paritosh): interpretation**

## Question

The study asks whether raw momentum, residual momentum, or volatility-managed momentum retains positive performance after explicit trading frictions. Four hypotheses were fixed before inspecting the study results:

1. Raw 12–1 momentum has positive net Sharpe out of sample.
2. Residual momentum improves net Sharpe and crash drawdown relative to raw momentum.
3. Volatility management reduces crash drawdown without eliminating net performance.
4. The selected result remains statistically credible after eight-trial correction.

The complete design is in [`docs/preregistration.md`](docs/preregistration.md). The trial identifiers, windows, metrics, cost model, capacity grid, crash periods, and context factors were fixed before the empirical run.

## Data

### Equity panel

The local equity panel contains `9,065,188` daily rows for `2,554` securities from January 3, 2007 through April 17, 2026. The source universe is the current iShares IWV equity basket. It is not a point-in-time history of Russell 3000 constituents. Name coverage rises from `1,373` in 2007 to `2,554` in 2026; `2,092` names meet the final-date price and liquidity screen.

The investability rule requires an adjusted price of at least `$5` and trailing 20-day average dollar volume of at least `$5M`. Market data include adjusted close, daily high and low, and volume. French daily and monthly market excess return (MKT-RF), Small Minus Big (SMB), High Minus Low (HML), risk-free return (RF), and momentum series provide the external factor inputs.

### Survivorship and universe bound

The source list creates a combined survivorship and universe-selection problem. A separate artifact compares a current-IWV Up Minus Down (UMD) replica with French UMD. The replica uses monthly 2×3 size and momentum sorts, current holding quantities multiplied by historical prices as a size proxy, and next-month holdings.

| Frequency | Overlap | N | Correlation | Replica ann. mean | French ann. mean | Ann. gap | Tracking error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Daily | 2008-02-01 to 2026-04-17 | 4,581 | 0.791924 | 0.025643 | 0.019440 | 0.006202 | 0.123487 |
| Monthly | 2008-02-29 to 2026-03-31 | 218 | 0.745473 | 0.014171 | 0.008257 | 0.005915 | 0.120171 |

Source: [`results/published/survivorship_bound.csv`](results/published/survivorship_bound.csv).

![Current-IWV UMD replica and French UMD](results/published/survivorship_bound.png)

**TODO(Paritosh): interpretation**

## Methods

### Signals

Raw momentum is the log adjusted-price return from `t-252` to `t-21`. At a formation date, eligible names with valid signals are ranked cross-sectionally.

Residual momentum is estimated monthly. For each stock, monthly excess returns are regressed on French monthly MKT-RF, SMB, and HML with an intercept. Each regression uses at most the preceding 36 months and requires at least 24 valid observations. A monthly signal sums residuals from `t-12` through `t-2` and divides by their sample standard deviation over that interval. Weekly residual portfolios carry forward the most recently completed monthly signal.

### Portfolios and timing

Each portfolio holds a unit long position in the top decile and a unit short position in the bottom decile. The primary results use equal weights within each leg. Monthly formation uses the last observed trading date of the month; weekly formation uses Friday or the last observed date in a Friday-ending week. A signal observed at the close of `t` first affects returns on `t+1`.

Volatility-managed variants estimate realized strategy volatility from the preceding 126 live daily returns, annualize it with `sqrt(252)`, target 12%, cap the multiplier at 2, and lag that multiplier by one trading day.

### Trading costs

Costs are estimated separately for every name and every change in weight:

- The half-spread is the Corwin–Schultz high-low estimate, floored at zero and averaged over 21 observations.
- Impact is `Y × sigma_i × sqrt(Q_i / ADV_i)`, where `Y = 1`, `sigma_i` is trailing 20-day daily volatility, `Q_i` is AUM times absolute weight change, and `ADV_i` is trailing 20-day average dollar volume.
- Borrow is 50 basis points annually on ordinary short notional. It is 300 basis points when ADV is below `$10M` or price is below `$10`.
- Daily one-way turnover is `0.5 × sum(abs(delta weight_i))`.

The sensitivity grid crosses `Y` in `{0.5, 1, 2}` with borrow multipliers in `{0.5, 1, 2}`.

### Selection and inference

The selection window is January 2008 through December 2016. Five chronological folds come from the purged walk-forward splitter with a four-week embargo. The score is the arithmetic mean of valid fold-level annualized net Sharpes at `$10M`. Ties follow the fixed trial order.

The held-out test window is January 2017 through April 17, 2026. Reported statistics are annualized gross and net Sharpe, a 95% asymptotic net-Sharpe interval, Newey–West mean-return t-statistic with lag `floor(4 × (T / 100)^(2 / 9))`, maximum drawdown, average daily one-way turnover, hit rate, Probabilistic Sharpe Ratio against zero, and Deflated Sharpe Ratio with `N = 8`. Two-sided Newey–West p-values receive BH and BY adjustments across the eight trials at a 10% discovery rate.

## Results

### Selection window

| Variant | Full-window daily Sharpe | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean fold Sharpe | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `raw_unscaled_monthly` | -0.045773 | -1.493581 | -0.358698 | 0.448477 | -0.252277 | -0.865048 | -0.504225 | No |
| `raw_unscaled_weekly` | -0.078031 | -2.388893 | -0.930453 | -0.188779 | -0.528126 | -1.001059 | -1.007462 | No |
| `raw_scaled_monthly` | -0.033697 | -0.828479 | -0.186574 | 0.433865 | -0.301498 | -0.763092 | -0.329156 | Yes |
| `raw_scaled_weekly` | -0.060234 | -1.560793 | -0.694450 | -0.153072 | -0.513241 | -0.870226 | -0.758356 | No |
| `residual_unscaled_monthly` | -0.064605 | -0.872952 | -0.378954 | -0.441884 | -2.150461 | -1.156946 | -1.000239 | No |
| `residual_unscaled_weekly` | -0.078087 | -0.989272 | -0.515016 | -0.928784 | -2.124631 | -1.455213 | -1.202583 | No |
| `residual_scaled_monthly` | -0.079881 | -5.556437 | -0.330227 | -0.564817 | -2.284622 | -1.088485 | -1.964918 | No |
| `residual_scaled_weekly` | -0.097184 | -6.375618 | -0.585708 | -1.086414 | -2.250956 | -1.410022 | -2.341743 | No |

Source: [`results/published/variants_selection.csv`](results/published/variants_selection.csv).

**TODO(Paritosh): interpretation**

### Held-out test window

Each variant has `2,335` live daily observations. Sharpe ratios and their confidence limits are annualized. Turnover is average daily one-way turnover.

| Variant | Selected | Gross Sharpe | Net Sharpe | 95% net-Sharpe interval | NW t | Max drawdown | Turnover | Hit rate | PSR | DSR, N=8 | BH | BY |
| --- | :---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `raw_unscaled_monthly` | No | 0.436367 | 0.045987 | [-0.599336, 0.691310] | 0.156651 | -0.519634 | 0.028928 | 0.548608 | 0.555540 | 0.096779 | No | No |
| `raw_unscaled_weekly` | No | 0.398953 | -0.308799 | [-0.943883, 0.326286] | -1.055476 | -0.796707 | 0.058421 | 0.534475 | 0.170296 | 0.007846 | No | No |
| `raw_scaled_monthly` | Yes | 0.577135 | 0.059822 | [-0.585004, 0.704648] | 0.200849 | -0.219232 | 0.019840 | 0.546895 | 0.572142 | 0.104001 | No | No |
| `raw_scaled_weekly` | No | 0.609410 | -0.259668 | [-0.899868, 0.380531] | -0.877939 | -0.433519 | 0.035212 | 0.534904 | 0.213315 | 0.012343 | No | No |
| `residual_unscaled_monthly` | No | 0.518108 | -0.150212 | [-0.792519, 0.492095] | -0.505003 | -0.440997 | 0.033203 | 0.515203 | 0.323346 | 0.028395 | No | No |
| `residual_unscaled_weekly` | No | 0.510485 | -0.270476 | [-0.911445, 0.370494] | -0.910506 | -0.499847 | 0.037857 | 0.512206 | 0.204100 | 0.011404 | No | No |
| `residual_scaled_monthly` | No | 0.511020 | -0.302789 | [-0.943419, 0.337841] | -0.961049 | -0.461197 | 0.039165 | 0.512634 | 0.177129 | 0.008734 | No | No |
| `residual_scaled_weekly` | No | 0.491010 | -0.440623 | [-1.079664, 0.198417] | -1.413807 | -0.529238 | 0.043547 | 0.510921 | 0.088282 | 0.002513 | No | No |

Source: [`results/published/variants_test.csv`](results/published/variants_test.csv).

![Test-window cumulative net returns](results/published/figures/research_cumulative_net.png)

![Test-window net Sharpe intervals](results/published/figures/research_sharpe_ci.png)

**TODO(Paritosh): interpretation**

## Robustness

### Cost sensitivity

The selected variant is evaluated at `$10M` for all nine registered cost combinations.

| Impact Y | Borrow multiplier | Net Sharpe | Ann. net return | Ann. spread | Ann. impact | Ann. borrow |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.5 | 0.131601 | 0.016971 | 0.047790 | 0.005760 | 0.003485 |
| 0.5 | 1.0 | 0.104574 | 0.013486 | 0.047790 | 0.005760 | 0.006971 |
| 0.5 | 2.0 | 0.050518 | 0.006515 | 0.047790 | 0.005760 | 0.013942 |
| 1.0 | 0.5 | 0.086809 | 0.011211 | 0.047790 | 0.011519 | 0.003485 |
| 1.0 | 1.0 | 0.059822 | 0.007726 | 0.047790 | 0.011519 | 0.006971 |
| 1.0 | 2.0 | 0.005846 | 0.000755 | 0.047790 | 0.011519 | 0.013942 |
| 2.0 | 0.5 | -0.002375 | -0.000308 | 0.047790 | 0.023038 | 0.003485 |
| 2.0 | 1.0 | -0.029267 | -0.003793 | 0.047790 | 0.023038 | 0.006971 |
| 2.0 | 2.0 | -0.083052 | -0.010764 | 0.047790 | 0.023038 | 0.013942 |

Source: [`results/published/costs_sensitivity.csv`](results/published/costs_sensitivity.csv).

### Capacity

The capacity grid contains 41 geometric AUM levels from `$1M` to `$10B`. The table below shows selected portfolio rows; the artifact also reports long and short legs at every level.

| AUM | Ann. gross return | Ann. net return | Net Sharpe | Ann. spread | Ann. impact | Ann. borrow |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $1M | 0.074006 | 0.015602 | 0.121049 | 0.047790 | 0.003643 | 0.006971 |
| $10M | 0.074006 | 0.007726 | 0.059822 | 0.047790 | 0.011519 | 0.006971 |
| $100M | 0.074006 | -0.017182 | -0.131891 | 0.047790 | 0.036427 | 0.006971 |

The bisection results are `$27,881,267` for portfolio break-even and `$9,821,719` for half of the `$1M` net Sharpe. The long-leg crossings are `$4,355,746,000` and `$1,102,015,000`. The short leg is net negative at `$1M`, so neither crossing is bracketed for that leg.

Source: [`results/published/capacity.csv`](results/published/capacity.csv).

![Square-root-impact capacity](results/published/figures/research_capacity.png)

### Crash windows

| Window | Variant | N | Cumulative net return | Max drawdown |
| --- | --- | ---: | ---: | ---: |
| Mar–May 2009 | `raw_unscaled_monthly` | 63 | -0.528182 | -0.582644 |
| Mar–May 2009 | `raw_scaled_monthly` | 63 | -0.152087 | -0.178670 |
| Mar–May 2009 | `residual_unscaled_monthly` | 0 | N/A | N/A |
| Nov 2020 | `raw_unscaled_monthly` | 20 | -0.163353 | -0.300225 |
| Nov 2020 | `raw_scaled_monthly` | 20 | -0.035821 | -0.073537 |
| Nov 2020 | `residual_unscaled_monthly` | 20 | 0.002554 | -0.058661 |
| 2022 | `raw_unscaled_monthly` | 251 | 0.210813 | -0.280624 |
| 2022 | `raw_scaled_monthly` | 251 | 0.109244 | -0.096091 |
| 2022 | `residual_unscaled_monthly` | 251 | -0.026168 | -0.126761 |

The full artifact also reports all three variants on the ten worst daily French WML dates in the test window. Residual momentum has no 2009 observation because the panel does not contain enough prior data for both its regression and residual-aggregation warm-up.

Source: [`results/published/crashes.csv`](results/published/crashes.csv).

![Registered crash windows](results/published/figures/research_crashes.png)

### Value weighting and context zoo

The non-trial value-weighted check applies the selected raw, scaled, monthly specification using current holding quantities as its size proxy. It has `2,335` test observations and net annualized Sharpe `0.473410`.

The context zoo is corrected separately from the registered momentum trials. P-values are two-sided, so a survivor can represent a return significantly opposite the signal’s registered sign.

| Context factor | N | Net Sharpe | NW t | Raw p | BH p | BY p | BH | BY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `one_month_reversal` | 2,335 | -1.267153 | -4.345775 | 0.000014 | 0.000056 | 0.000116 | Yes | Yes |
| `low_vol_bab` | 2,335 | -0.688862 | -2.224419 | 0.026120 | 0.037283 | 0.077673 | Yes | Yes |
| `high_52_week` | 2,335 | -0.501881 | -1.643759 | 0.100226 | 0.100226 | 0.208804 | No | No |
| `idiosyncratic_volatility` | 2,063 | -0.739715 | -2.197815 | 0.027962 | 0.037283 | 0.077673 | Yes | Yes |

Source: [`results/published/zoo.csv`](results/published/zoo.csv) and [`results/published/summary.json`](results/published/summary.json).

**TODO(Paritosh): interpretation**

## Limitations

The current-IWV source universe omits securities that left the index before the holdings snapshot and includes only names present at that snapshot. The survivorship comparison measures a combined difference and cannot identify a causal adjustment.

Historical market capitalizations and historical fund quantities are not available. The primary portfolios therefore use equal-weight legs; the value-weighted robustness check uses current quantities and is not point-in-time.

The spread model is inferred from daily high and low prices, while impact uses daily volatility and average dollar volume. Neither captures intraday order scheduling, participation constraints, venue fragmentation, crowding, locate availability, or recalls. The hard-to-borrow rule is a proxy rather than a securities-lending history.

The residual signal cannot be evaluated in the March–May 2009 window because a panel beginning in 2007 does not satisfy its combined warm-up. The context zoo’s idiosyncratic-volatility series also has fewer live observations than the other context factors.

All test results use one historical period and one current-constituent universe. The reported confidence intervals, PSR, DSR, and adjusted p-values quantify selected forms of uncertainty but do not remove data-source, model, or implementation uncertainty.

## Conclusion

The registered workflow produces an eight-row held-out result table, per-name net returns, selection diagnostics, cost sensitivity, leg-level capacity, crash windows, and a separately corrected context zoo. The exact outputs are reproducible with `make research` when the ignored source panel and French files are available.

**TODO(Paritosh): interpretation**

## Appendix: negative SUE/Sloan pilot

An earlier bounded pilot combined Standardized Unexpected Earnings and Sloan accruals on 33 large-cap stocks using public earnings and filing data. It was an operational test of point-in-time alignment, preprocessing, portfolio accounting, and real-data failure handling. Its held-out result was negative and is not part of the registered eight-trial momentum study, the headline table, or the current multiple-testing correction. The pilot code and bounded configuration remain in the repository because they exercise the separate fundamentals path.

**TODO(Paritosh): interpretation**

## References

- Jegadeesh, N., and Titman, S. (1993). “Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency.” *Journal of Finance*, 48(1), 65–91.
- Blitz, D., Huij, J., and Martens, M. (2011). “Residual Momentum.” *Journal of Empirical Finance*, 18(3), 506–521.
- Barroso, P., and Santa-Clara, P. (2015). “Momentum Has Its Moments.” *Journal of Financial Economics*, 116(1), 111–120.
- Daniel, K., and Moskowitz, T. J. (2016). “Momentum Crashes.” *Journal of Financial Economics*, 122(2), 221–247.
- Corwin, S. A., and Schultz, P. (2012). “A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices.” *Journal of Finance*, 67(2), 719–760.
- Bailey, D. H., and López de Prado, M. (2014). “The Deflated Sharpe Ratio.” *Journal of Portfolio Management*, 40(5), 94–107.
- Harvey, C. R., Liu, Y., and Zhu, H. (2016). “…and the Cross-Section of Expected Returns.” *Review of Financial Studies*, 29(1), 5–68.
