# P1 Memo — Cross-Sectional Equity Factor Research

## Executive Summary

P1 asks a simple question with realistic implementation constraints: do two classic cross-sectional signals, Standardized Unexpected Earnings and Sloan accruals, still show predictive power after point-in-time alignment, sector and size neutralization, weekly rebalancing, and explicit trading frictions? The current implementation now answers that question end to end on real free/public data, but the first completed live run is best understood as an operational smoke test rather than a final investable result set.

The completed live run used [`configs/p1_real_smoke.yaml`](configs/p1_real_smoke.yaml), a bounded real-data configuration built to validate the production path inside a reasonable wall-clock window. That run covered 33 curated large-cap US equities from January 1, 2022 through December 31, 2024, with a held-out test window starting January 1, 2024. The research stack completed successfully, populated all required cache artifacts, generated the expected research trace files, and produced non-empty IC, IC decay, Fama-MacBeth, turnover, and Deflated Sharpe outputs.

Economically, the results are weak. Overall rank IC is `-0.0082`, overall net Sharpe is `-0.0829`, and the Deflated Sharpe Ratio is `0.0616`. The held-out 2024 test window is also weak, with rank IC `-0.0018`, net Sharpe `-0.0799`, and DSR `0.1377`. Fama-MacBeth slopes exist for both factors, but Newey-West t-stats remain small on both train and test slices. The current conclusion is therefore negative: the present free-data implementation does not yet deliver a convincing positive edge on this bounded real-data universe.

That negative result is still useful. It demonstrates that the project has moved past scaffold status. The code now enforces explicit real-data mode, fails fast on missing caches, supports bounded real-data configs for live validation, and produces reproducible empirical outputs instead of placeholder text or silent synthetic fallbacks.

## Research Question and Motivation

The point of this project is not to prove that every well-known anomaly still works mechanically. The point is to build a compact but defensible research pipeline that would survive technical scrutiny in a quant internship interview. That means the implementation has to do more than compute textbook formulas. It has to answer the harder practical questions:

- Are the signals aligned only after the market could have known them?
- Are the factor values distorted by sector composition or size exposure?
- Does performance survive trading frictions and turnover?
- Are the reported Sharpe ratios meaningful after accounting for multiple testing?

SUE and Sloan accruals were chosen because they are economically grounded and complementary. SUE targets the earnings-surprise channel and post-earnings-announcement drift. Sloan accruals target the persistence difference between accrual-heavy and cash-flow-heavy earnings. In a clean implementation, those signals should give a reasonable first pass at both event-driven and accounting-driven cross-sectional return predictability.

## Data and Sample

The production implementation uses only free/public sources:

- Seed universe and CIK mapping: SEC `company_tickers_exchange.json`
- Daily market data and basic metadata: `yfinance`
- Earnings dates and analyst EPS estimates: `yfinance` earnings dates endpoint
- Filing-dated annual statement fields: SEC submissions and companyfacts APIs

The canonical full-scale target configuration remains [`configs/p1_config.yaml`](configs/p1_config.yaml): roughly 3,000 US names, 2010 through 2024, cached under `data/market_data/p1` by default. That run is now code-complete but still expensive in practice because public endpoints rate-limit aggressively and several stages remain per-ticker rather than batch-native.

The completed live run in this memo used the bounded config below:

- Config: `configs/p1_real_smoke.yaml`
- Cache root: `data/market_data/p1_smoke_caps`
- Results root: `results/real_smoke_caps`
- Date range: January 1, 2022 to December 31, 2024
- Test start: January 1, 2024
- Final universe: 33 large-cap names with usable real-data coverage

Cache summary from the live smoke run:

- `universe_shape`: `(33, 10)`
- `prices_shape`: `(24816, 8)`
- `earnings_shape`: `(3022, 3)`
- `balance_sheet_shape`: `(529, 9)`
- `filings_shape`: `(236, 6)`
- `sector_coverage`: `33`

## Methodology

### Universe Construction

The repo now builds the investable universe from a public exchange directory, enriches it with market snapshot data and market-cap metadata, and filters by the specified minimum thresholds:

- market cap at least `$50M`
- price at least `$5`
- ADTV at least `$1M`

For the smoke run, the universe was bounded with an explicit curated `seed_tickers` list so the live path could be exercised on names that actually expose earnings calendars and filing coverage through the chosen public sources. That is a pragmatic compromise for validation, not the final intended research universe.

### Factor Construction

SUE is computed from actual versus expected EPS and normalized by trailing surprise volatility. The implementation uses point-in-time event dates and only makes each surprise observable starting on the next business day after the earnings date. That prevents the old silent lookahead problem where an event could leak into the signal before a tradable date.

Sloan accruals are computed from annual filing-dated statement data. The signal is aligned to the next business day after the filing date, not to the fiscal period end. The free-data companyfacts coverage is incomplete for some tags, especially cash. To avoid dropping the entire accrual signal when cash is missing, the current implementation treats missing cash as zero rather than discarding the observation. That is not ideal, but it materially improves usable coverage on free SEC data and is documented as a limitation rather than hidden.

### Preprocessing

The preprocessing stack follows the requested order exactly:

1. winsorize cross-sectionally at `1/99`
2. sector-neutralize
3. size-neutralize
4. standardize cross-sectionally

The combined signal is the mean of the available standardized factors at each date. This allows the pipeline to keep running even when one factor is temporarily sparse, but it also means the combined signal can be dominated by one component when the other is missing. That behavior is visible in the smoke run and should remain part of the diagnostic interpretation.

### Portfolio Construction and Costs

The backtest forms weekly quintile portfolios and takes an equal-weight long Q5 versus short Q1 position. Turnover is tracked explicitly. Trading costs are modeled as:

- 5 bps half-spread
- 3 bps slippage
- 50 bps annual short borrow cost

The backtest code now reports turnover, transaction costs, borrow costs, gross returns, and net returns instead of collapsing everything into a single uninspected PnL series.

### Statistical Output

The pipeline reports:

- rank IC
- Pearson IC
- IC decay
- Fama-MacBeth slopes with Newey-West t-stats
- gross Sharpe
- raw/net Sharpe
- max drawdown
- Deflated Sharpe Ratio
- Bonferroni-style multiple-testing threshold

The minimal AlphaEngine trace requirement is also satisfied through:

- [`docs/alpha_engine_trace/real_smoke_caps/blueprint.json`](docs/alpha_engine_trace/real_smoke_caps/blueprint.json)
- [`docs/alpha_engine_trace/real_smoke_caps/ambiguity_log.md`](docs/alpha_engine_trace/real_smoke_caps/ambiguity_log.md)

## Results

### Summary Table

| Metric | Train | Test | Overall |
| --- | ---: | ---: | ---: |
| Rank IC | -0.0116 | -0.0018 | -0.0082 |
| Pearson IC | -0.0152 | 0.0003 | -0.0099 |
| Gross Sharpe | -0.0206 | 0.0272 | -0.0087 |
| Raw / Net Sharpe | -0.0860 | -0.0799 | -0.0829 |
| Max Drawdown | -0.2933 | -0.0995 | -0.2933 |
| Deflated Sharpe Ratio | 0.0841 | 0.1377 | 0.0616 |
| Avg Turnover | 0.1877 | 0.1891 | 0.1882 |
| Total Return | -0.0670 | -0.0169 | -0.0827 |

### Fama-MacBeth

Train window:

- `sue` coefficient: `-0.000124`, t-stat: `-0.126`
- `accruals` coefficient: `-0.000518`, t-stat: `-0.537`
- usable periods: `100`

Held-out test window:

- `sue` coefficient: `0.001017`, t-stat: `1.079`
- `accruals` coefficient: `0.000321`, t-stat: `0.309`
- usable periods: `53`

Overall:

- `sue` coefficient: `0.000271`, t-stat: `0.370`
- `accruals` coefficient: `-0.000227`, t-stat: `-0.312`
- usable periods: `153`

### Interpretation

There is no evidence here of a robust positive signal after the requested implementation choices. The IC numbers are negative overall, the cost-aware Sharpe is slightly negative on both train and test, and the DSR is far from compelling. The only mildly encouraging number is the positive test-window SUE Fama-MacBeth slope, but the corresponding t-stat is only `1.079`, which is not enough to support a strong claim.

That does not mean the project failed. It means the pipeline is finally behaving like research rather than presentation. Weak empirical results are informative when they come from a point-in-time, cost-aware implementation. In fact, one useful takeaway is that the data-engineering fixes mattered. Earlier in the implementation, the pipeline could silently fall back to synthetic data, return empty earnings caches without complaint, and wipe out the accrual signal because missing cash values were treated as fatal. The current results are at least grounded in real inputs and explicit failure modes.

## What Didn’t Work

Several things broke during the first live implementation pass.

First, the original SEC requests used a placeholder user agent (`local@localhost`) and were rejected with HTTP 403 errors. The fix was to move to a contact-style user agent string that SEC endpoints accept.

Second, the old runtime silently switched to synthetic data when caches were missing. That behavior has been removed. Real mode now fails fast and synthetic mode must be requested explicitly.

Third, yfinance earnings collection initially returned empty results because the underlying parser requires `lxml`. Since the ImportError was swallowed inside the broad `except` block, the downloader produced a zero-row earnings cache that looked superficially valid. Installing `lxml` and refusing to trust an empty cached earnings file fixed that failure mode.

Fourth, the live Sloan accrual signal initially collapsed to all-NaN values because many public companyfacts rows omit cash tags. The pipeline now treats missing cash as zero for the accrual calculation, which restores usable coverage on the public dataset.

Finally, the default full-scale config remains operationally heavy. A from-scratch build on broad public data is still dominated by rate limits and per-ticker calls. The bounded smoke config proves the path works, but it also shows where the current performance bottlenecks are.

## Limitations

This memo should be read with several limitations in mind.

The completed live run is not the intended final universe. It is a bounded real-data smoke configuration using curated liquid large caps. That improves coverage and wall-clock feasibility, but it also introduces sample-selection bias and weakens the claim relative to the full broad-universe research target.

The public data stack is noisy. yfinance earnings endpoints, public analyst estimates, and SEC companyfacts tags are materially weaker than institutional feeds. Missing tags, restatements, and endpoint rate limits are all genuine sources of measurement error here.

The portfolio is deliberately simple. Equal-weight quintiles with a fixed short-borrow assumption are appropriate for a first research pass, but they do not approximate a full risk-model-aware portfolio construction process.

The statistical conclusions are therefore modest. The current pipeline is credible enough to support technical discussion, but the empirical evidence is not yet strong enough to claim that the implemented factor stack survives realistic deployment constraints.

## Next Steps

The next meaningful steps are clear:

1. Scale the same real-data path to the intended broader universe with better cache reuse and more rate-limit-aware downloads.
2. Improve earnings coverage, either by making the yfinance collection path more resilient or by adding a second public earnings-calendar source.
3. Expand balance-sheet tag coverage so Sloan inputs rely less often on missing-value fallbacks.
4. Add explicit diagnostics for factor coverage by date, so sparse-factor periods are visible before portfolio construction.
5. Re-run the memo on the full intended sample once the data build is practical.

## References

- Sloan, R. G. (1996). *Do Stock Prices Fully Reflect Information in Accruals and Cash Flows About Future Earnings?*
- Bernard, V. L., and Thomas, J. K. (1989). *Post-Earnings-Announcement Drift.*
- López de Prado, M. (2018). *Advances in Financial Machine Learning.*
- Bailey, D. H., and López de Prado, M. (2014). *The Deflated Sharpe Ratio.*

## Russell-3000 risk decomposition and capacity
This week extends the project from infrastructure into a first live read on a broad US equity universe. The working universe comes from the iShares Russell 3000 ETF (`IWV`) equity basket. The raw source list contained 2,585 names; after ticker normalization and request hygiene, 2,582 names were actually sent through the market-data pull; 2,539 names resolved cleanly in the final panel. That is 98.3% coverage against requested names and 98.2% against the sourced basket, which is good enough for a first research-quality cut and materially broader than the earlier bounded smoke runs. The live price panel used here spans 2024-04-19 -- 2026-04-17 and is therefore long enough to estimate a simple BARRA-style cross-sectional risk model, but still short enough that every statistical claim should be treated as provisional rather than durable.

The alpha choice is deliberately narrow: a daily-rebalanced 12-1 momentum decile spread built only from price history. Concretely, the signal is the cross-sectional rank of the log return from `t-252` to `t-21`, then formed into an equal-weight long top decile versus short bottom decile portfolio with dollar neutrality at the book level. This is the most disciplined factor we can compute today from the Russell panel without pretending we already have point-in-time fundamentals wired into the new universe. Richer parts of the factor zoo, including earnings-based and accrual-based signals, remain relevant, but they depend on a fundamentals ingestion path that is not yet attached to the Russell-3000 panel. Price momentum is therefore the right bridge: economically standard, easy to audit, and honest about the current data boundary.

On this first live run, the momentum spread produces a gross daily Sharpe of 0.44 and a net Sharpe of 0.38 after charging 5 bps of spread plus 2 bps of slippage per unit of turnover. The Newey-West t-statistic at lag 5 is 0.43, while the probabilistic Sharpe ratio is 0.64. With only 227 live trading days after the full formation window, sampling error is still large, so a moderate in-sample Sharpe should not be read as strong evidence of a persistent edge. Rank IC remains positive through 63 days and turns negative at 126 days. Taken together, the right interpretation is not “momentum is solved,” but “the broad-universe pipeline can now produce concrete, auditable numbers from real data.”

The BARRA decomposition is similarly useful because it shows what kind of risk the portfolio is actually carrying. The fitted style block includes size, market beta, realized volatility, and momentum; sector exposures come from the `universe.csv` sector labels. The aggregated variance split is currently momentum 68.3%, other style 8.4%, sector 4.6%, and specific 18.8%. That pattern is plausible for a single-factor long-short portfolio on a universe this large. Momentum is the largest variance component, while specific risk remains material and the remaining style and sector blocks are smaller.

Capacity should be interpreted with the same caution. The Almgren-Chriss style sweep did not locate a break-even AUM within the existing $1M to $1B log-spaced grid; net alpha remained positive at the ceiling, so this is a limitation of the sweep range rather than evidence that the strategy cleanly supports more than $1B. That result is directionally useful but not production-grade. The current estimate assumes a constant participation-rate style liquidity mapping and compresses trading into a single reduced-form impact curve. It does not yet model name-level scheduling, crowding, intraday seasonality, or endogenous turnover changes as capital scales. In other words, the output is a disciplined first benchmark for “how quickly does edge erode under a simple impact assumption,” not a final statement of deployable capacity.

The main result of Week 4 is therefore operational as much as economic. We now have a Russell-3000 panel on disk, a reusable runner that pushes that panel through a BARRA-style risk decomposition and a capacity report, and small published outputs in `results/published/`. That closes an important loop in the project. The next step is not to overclaim from two years of price-only history, but to extend the same universe with point-in-time fundamentals so the broader factor zoo can be tested on the same real panel and compared on equal footing.

## Week 2 — multi-factor zoo survivors
Of 5 factors tested on the Russell-3000 2-year panel, 0 survive Bonferroni and 0 survive BH at FDR=0.10.

Three factors were computable in the current local workspace: `momentum_12_1`, `sloan_accruals`, and `bab`. The local balance-sheet cache supplies accrual observations, while `sue_pead` has no usable surprise observations and `qmj` has no income-statement input. Skipped factors are conservatively treated as non-survivors in the multiple-testing screen, and all raw caches remain outside version control.

| Factor | Status | Gross Sharpe | Net Sharpe | IC | NW t-stat | Deflated Sharpe | p-value | Bonferroni | BH |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `momentum_12_1` | computed | 0.44 | 0.38 | 0.0177 | 0.43 | 0.20 | 0.3331 | ✗ | ✗ |
| `sue_pead` | skipped: missing earnings inputs | — | — | — | — | — | 1.0000 | ✗ | ✗ |
| `sloan_accruals` | computed | 0.55 | 0.54 | -0.0145 | 0.75 | 0.32 | 0.2276 | ✗ | ✗ |
| `bab` | computed | -1.23 | -1.25 | 0.0083 | -1.76 | 0.00 | 0.9604 | ✗ | ✗ |
| `qmj` | skipped: missing income-statement inputs | — | — | — | — | — | 1.0000 | ✗ | ✗ |

Momentum stayed aligned with the corrected baseline at gross Sharpe `0.4429` and Newey-West t-stat `0.4313`. Its five-trial deflated Sharpe is `0.2016`, distinct from the single-trial probabilistic Sharpe reported by the baseline. Momentum IC remains modestly positive across `1d/5d/21d/63d = 0.0177/0.0188/0.0190/0.0223`, while BAB decays from `0.0083` at `1d` to negative by `5d`, `21d`, and `63d`.

The caveat is unchanged and should be taken literally: the Russell-3000 live panel still covers only `2024-04-19` to `2026-04-17`, which is a short window for a five-factor zoo. No factor survives either correction, and the incomplete fundamentals coverage must be resolved before this survivor panel becomes economically informative.

## 2007–2026 survivorship bound

The extended price build uses the current IWV equity basket rather than attempting to reconstruct historical Russell membership. It resolved 2,554 of 2,572 requested names, or 99.3%, and produced 9,065,188 daily rows from January 3, 2007 through April 17, 2026. Annual name coverage rises from 1,373 in 2007 to 2,554 in 2026. The point-in-time liquidity screen requires price of at least `$5` and trailing 20-day average dollar volume of at least `$5M`; 2,092 names pass on the final date.

The comparison portfolio follows a monthly 2x3 UMD construction. Size is split at the cross-sectional median, prior 2–12 month return is split at the 30th and 70th percentiles, each leg is value-weighted, and the small and big winner-minus-loser portfolios are averaged. Formation weights are first used in the next calendar month. Current IWV holding quantities multiplied by historical adjusted prices provide the size-weighting proxy, so this is deliberately a bound rather than an exact reconstruction of the academic portfolio.

| Frequency | Overlap | Correlation | Replica annualized mean | French annualized mean | Annualized mean gap | Tracking error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Daily | 2008-02-01 to 2026-04-17 | 0.792 | 2.56% | 1.94% | 0.62% | 12.35% |
| Monthly | 2008-02-29 to 2026-03-31 | 0.745 | 1.42% | 0.83% | 0.59% | 12.02% |

Table note: the annualized mean gap is `current-IWV replica minus French UMD`. The positive gap is interpreted as an estimate of combined survivorship plus universe bias. It is not a pure survivorship estimate and does not identify either component causally. The 0.59% monthly result is the cleaner summary because the replica is formed monthly; the partial April 2026 month is excluded from that comparison.
