# Pre-Registration — Volatility Forecast Comparison

## Research question
Can classical time-series models (ARIMA, GARCH) and machine-learning models (HAR-RV, gradient boosting) forecast S&P 500 realized volatility over the next 21 trading days more accurately than naive benchmarks (random walk, historical mean, EWMA) and the market's own forecast, the VIX — and if so, is the improvement large enough to trade profitably on the gap between implied and realized volatility, net of costs?

## Target and horizon
Target: realized volatility over the next 21 trading days, `rv.shift(-21)`, where `rv = 100 · √252 · std(daily log returns over 21 days)` with the sample standard deviation (ddof = 1) — annualized, in vol points, the VIX's scale. On the variance scale the target is `(rv.shift(-21) / 100)²`. Horizon: 21 trading days, approximately the VIX's 30-calendar-day window. The variance-swap payoff proxy in notebook 07 uses its own estimator (an uncentered sum of squared returns), stated there.

Realized volatility is the target rather than the VIX itself because the VIX is a forward-looking forecast of realized volatility — forecasting it would be forecasting a forecast. What matters is the discrepancy between that forecast and the true value, realized volatility, which is where any edge in option pricing lives. The horizon is 21 trading days because it matches the VIX's 30-calendar-day window, so the models and the VIX forecast the same quantity and the comparison is fair; it is also the horizon of the instrument that would be traded on the gap. It is short enough that the models' conditional information has not yet decayed to the unconditional mean.

## Information set and timestamp
A forecast made on date *t* may use anything dated ≤ *t*: S&P 500 returns and realized vol, the VIX, VIX3M and VVIX. Nothing dated after *t*. The forecast timestamp is after the VIX's 4:15pm ET close; the target's first return interval starts at the 4:00pm SPX close, so the VIX carries 15 minutes of that interval — an available-data design, disclosed, not a 4:00pm tradable signal.

## Sample and evaluation protocol
- Data: S&P 500 (^GSPC), VIX, VIX3M and VVIX daily closes from Yahoo Finance; snapshot pulled 2026-07-24 and kept unchanged.
- Training sample: 1990-01 → 2022-11-18. Notebooks 01–05 use nothing else. Supervised training origins must have labels that mature by that date (the last 21 origins do not, and are dropped — the purge).
- Evaluation window: forecast origins 2022-11-21 → 2025-06-24, chosen so that every evaluation label ends by 2025-07-24, before the test set's first observation. Origins 2025-06-25 → 2025-07-24 are a one-horizon gap that belongs to neither set.
- Purging: at every boundary — training cutoff, inner and outer CV folds, refits — a training label must have matured by the boundary date; implemented as dropping the last 21 rows and verified against actual dates. No additional embargo, because every split is forward-only.
- Walk-forward design: model hyperparameters are fixed from notebook 05 and not retuned; model parameters are refit every 21 trading days on an expanding training window; between refits, model states are updated daily with the fixed parameters (ARIMA filtering, GARCH variance updates, new feature rows for HAR/boosting); forecasts are made daily from the current state.

## Reserved data
- Reserved period: forecast origins 2025-07-25 → the last origin with a complete 21-day label in the snapshot (about 2026-06-24). No analysis in notebooks 01–07 uses these observations. In notebook 08 the frozen model set is rolled through the period once, under the same rules and refit schedule; the result is reported whatever it is. This is a *historical final assessment with disclosed prior exposure* (see "Data examined before the confirmatory analysis"), not an untouched holdout.
- Prospective addendum: origins after the freeze date are genuinely prospective; observations between 2026-07-24 and the freeze date exist but were never downloaded, and are reported separately as an unexamined-existing sample. The addendum runs when at least 63 post-freeze origins have complete labels (roughly three non-overlapping windows — a directional check, not a powered test). New data are saved to a separate folder and checked against the snapshot for revisions; the models frozen at the end of notebook 06 are applied with no changes; the result is reported whatever it is.

## Benchmarks
Random walk with no drift (`rv_t`, the no-change forecast; no average past change is added), the expanding historical mean, EWMA/RiskMetrics (λ = 0.94), and the raw VIX. The decay λ = 0.94 is the value RiskMetrics reports for its daily data set (J.P. Morgan/Reuters, 1996, Sec. 5.3.2): the weighted average, across more than 480 series, of the per-series decay factors that minimize the RMSE of the variance forecast. The same document uses λ = 0.97 for one-month volatility, the horizon of this target; the protocol fixes the daily value in advance rather than tuning it, and a check on the training set (notebook 02, Part 4.1) finds that λ = 0.90 and λ = 0.97 both give a higher QLIKE than λ = 0.94 for this 21-day target, with the EWMA ahead of the random walk in all three cases, so the choice does not change which naive benchmark is locked. The naive comparator for the primary tests is the one of the three naive benchmarks with the lowest QLIKE on the training set from 1995 onward (notebook 02, Part 4) — locked before the evaluation set is seen: the EWMA with λ = 0.94 (training-set QLIKE 0.4012, against 0.4895 for the random walk and 0.8329 for the expanding mean). A calibrated VIX — a Mincer–Zarnowitz regression of realized on implied variance, fit on matured training pairs at each refit — is added in notebook 06 as a further benchmark.

## Secondary analyses
- The VIX level 21 days ahead as a second target: random walk, ARIMA, a HAR-style model on the VIX, gradient boosting; same window and rolling framework; scored by RMSE and MAE on the VIX level (not QLIKE, which targets a variance). Run rule: executed after the primary analysis is written up, if the report has not yet been finalized — decided before any secondary result is seen. Its results sit outside the primary decision family and do not affect the primary verdict.
- Training-scale sensitivity: HAR refit on the variance and log-variance scales, to measure the Jensen mismatch between models trained on the vol scale and scored by QLIKE.
- Clark–West test for the nested squared-error comparison HAR vs HAR + implied-vol features (a secondary, squared-error analysis; not applied to QLIKE).

## Metrics
Primary: QLIKE on the variance scale, `L(v, q) = v/q − ln(v/q) − 1` for realized variance `v` and forecast variance `q`, averaged over evaluation origins; forecasts are floored at a small positive value stated in `src/evaluation.py`. Secondary: RMSE and MAE on the vol scale. Reported only, never used for a decision: MAPE.

For simulation-based models the variance forecast scored by QLIKE is the mean of the pathwise 21-day variances; the vol forecast scored by RMSE/MAE is the mean of the pathwise 21-day volatilities (the target statistic computed on each simulated path, not the square root of the mean variance); intervals are percentiles of the pathwise targets.

QLIKE is primary because it penalizes under-forecasts more heavily than over-forecasts — the error that actually hurts a volatility seller, who sells insurance too cheaply when the forecast is too low — and because realized volatility is only a noisy estimate of true volatility: QLIKE is one of the few loss functions whose ranking of forecasts survives that noise (Patton, 2011), whereas RMSE on the volatility scale can rank the wrong model first. RMSE and MAE are secondary because they are the familiar metrics, read directly in vol points, and are named in the project brief; they are reported for readability, not for decisions. MAPE is reported only because it divides each error by the realized value, so calm periods dominate it and it penalizes over-forecasts more than under-forecasts — the opposite of what matters here; it appears in the tables for continuity with the brief.

## Statistical tests
Diebold–Mariano tests on QLIKE loss differentials with HAC (Newey–West) variance, bandwidth 21 (one horizon), with a prespecified sensitivity at bandwidth 42; the comparison is between forecasting *methods* under the rolling scheme, which is what makes DM-type inference usable for nested pairs. Holm correction across the primary comparison family. Mincer–Zarnowitz regressions (intercept 0, slope 1 jointly, HAC) and forecast-encompassing regressions against the VIX, on the variance scale.

Primary comparison family: EGARCH, HAR-RV (the three-component model on realized-vol features only) and gradient boosting with implied-vol features — each tested against (a) the locked naive comparator and (b) the raw VIX: six tests, Holm-corrected. ARIMA, Lasso-HAR, the no-implied-vol boosting ablation and the forecast combinations are reported as secondary, descriptive results. Forecast-combination weights are estimated from training/out-of-fold forecasts available at each origin, never from the completed notebook 06 table.

Power: on the training set, the Newey–West standard error of the QLIKE gap between two forecasts, scaled to an evaluation set of about 650 origins (about 31 non-overlapping months), implies a smallest detectable gap (95%, two-sided) of about 30% of the comparator's QLIKE for pairs of naive forecasts and 57–68% for comparisons that involve the VIX (notebook 02, Part 4.2). Gains below those sizes are unlikely to be statistically significant, so the Diebold–Mariano test, not the 10% threshold, is the binding condition. Results that are not significant are reported with their confidence intervals and are not read as evidence of no difference. The estimate uses training-set variability, which includes 2008 and 2020, and may overstate the noise of the calmer evaluation period.

## Subperiods and regimes
Calendar subperiods: 2022-11-21 → 2023-12-29; 2024; 2025-01-02 → 2025-06-24. Regime split: VIX at the forecast origin above vs. below its trailing one-year median — origin-time information only, never hindsight.

## Success criteria
Four separate verdicts, in this order:
1. **Beats the naive comparator:** a model's QLIKE over the evaluation set is at least 10% below the locked naive comparator's, and its Holm-adjusted Diebold–Mariano p-value is below 0.05. The 10% threshold is set at about half of the 18% by which the EWMA beats the random walk (the spread of QLIKE across the naive benchmarks on the training set, notebook 02 Part 4), because a gain smaller than the roughly 8% swing in the EWMA's own QLIKE across λ = 0.90 to 0.97 (Part 4.1) could come from re-specifying the benchmark, while half the step between two free forecasts is large enough to matter; the raw VIX is held to the same threshold. A statistically significant improvement below the threshold is reported as not practically useful.
2. **Beats the raw VIX:** the same test and threshold against the raw VIX. This is the verdict the title asks about.
3. **Adds information beyond the VIX:** the model's coefficient in the encompassing regression is significant (HAC) alongside the VIX.
4. **Economic value:** notebook 07, per the trading rule below, against constant short-variance exposure.

## Abandon criteria
If no model meets verdict 1, notebook 07 runs on the locked naive comparator's forecast and the study's verdict is "reject": the models do not add forecasting value over free benchmarks, and any economic value found in 07 is compensation for bearing variance risk, not forecasting skill.

## Trading rule (notebook 07)
- Candidate model: the model with the lowest out-of-fold QLIKE in notebook 05's development comparison — chosen on training data, before notebook 06 runs.
- Signal, at each position date: implied variance K = (VIX/100)² is compared with the candidate's forecast variance f². Short variance when K − f² exceeds the median of that gap over the training out-of-fold forecasts; long variance when the gap is negative; flat otherwise. (Implied exceeds realized most of the time, so "short whenever K > f²" would be constant short exposure; the rule trades only when the gap is large by the model's own historical standard.)
- Sizing: a fixed unit variance notional per position; P&L in variance points.
- Positions: one per 21 trading days, non-overlapping, entered at the first origin of each block from 2022-11-21.
- Costs: a strike haircut of 0.65 vol points per position against the position, with a sensitivity at 1.3 vol points — a research-proxy cost, stated as such. The base value is half the median 1-month bid-ask spread of synthetic S&P 500 variance swap rates built from SPX option quotes, 1.29 annualized vol points over 1996-2020 (Van Tassel, 2022, Table A.1, Panel C); each position is entered once and held to settlement, so it crosses the spread once. The sensitivity is the full median spread. These are synthetic spreads from option quotes, not dealer quotes for actual swaps, and the sample is older than the evaluation set; no executable quotes, collateral, financing or hedging costs are modeled.
- Benchmark strategies: constant short variance in every block, and a VIX-conditioned rule (short when the VIX at the origin is above its trailing one-year median), both at the same notional.
- Statistics: settlement-only — terminal payoffs, no interim mark-to-market. Sharpe on the non-overlapping block series (annualized by √12), hit rate, worst block, drawdown of cumulative block P&L. Beating the VIX statistically and collecting compensation for variance risk are reported as separate claims.
- Abandon case: the same rule run on the locked naive comparator's forecast.

## Data examined before the confirmatory analysis
Before this protocol was written, earlier drafts of the EDA and the classical baselines examined observations beyond the training set, and the baselines' specifications (the ARIMA order, the GARCH variant) were chosen on training data before the protocol existed; the protocol governs their evaluation. Between August and 5 September 2026: stationarity tests, transformation plots and ACF/PACF were computed on the full sample through 2026-07-24; static ARIMA and EGARCH forecasts from the single training-end origin were scored against realized volatility over 2022-11-21 → 2025-07-24 and over 2022-11-21 → 2026-07-24, which includes the period subsequently designated as reserved. Those scores, and the differing row-based splits they used, are retained in `reports/experiments.md` as exploratory history. Decisions that followed and were informed by those aggregate results: adding naive benchmarks and QLIKE to the protocol. Decisions not informed by them: the forward target (motivated by the label-overlap problem), the model families, and the test set (chosen on 2026-09-05, after the exposure).

On 5–6 September 2026 the notebooks were restricted to the training set under the split-first convention: notebooks 01–05 now use only observations through 2022-11-18 — the exploratory analysis; the classical baselines' fits, diagnostics and forecast paths from the training end, with no realized values; the protocol; and model development by out-of-fold cross-validation. This governs all subsequent work but does not make the evaluation or test sets previously unseen. Notebook 06 is the first complete comparison under this frozen protocol; notebook 08 is a historical final assessment with the prior exposure disclosed. Any independent-validation claim rests on the prospective addendum alone.

## References
- J.P. Morgan/Reuters (1996). *RiskMetrics — Technical Document*, Fourth Edition. New York, December 1996. Decay factors: Sec. 5.3.2 and Table 5.9.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
- Van Tassel, P. (2022). Equity volatility term premia. Federal Reserve Bank of New York Staff Reports, No. 867 (October 2018, revised April 2022). Table A.1, Panel C.

## Freeze
Date: 2026-11-23. Repository commit: the first commit of this repository; its hash is recorded under Amendments, because a commit cannot contain its own hash. Environment captured (`pip freeze`) at the same commit.

## Amendments
*Dated notes only.*

- 2026-11-23: Freeze record. The protocol above was frozen at commit `5120e3a53700ae3404bbb92db8d6d6ea12fceea2`, the first commit of this repository. This note records the hash and changes nothing in the protocol.
