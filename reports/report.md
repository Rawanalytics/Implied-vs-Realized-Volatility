# Implied vs. Realized Volatility: Can Time-Series and ML Models Beat the VIX?

## Summary

In this project I ask whether statistical and machine-learning models can forecast the S&P 500's volatility over the next month better than simple rules, and better than the VIX, which is the forecast built into option prices. I wrote down and committed every rule of the comparison before I ran it: the target, the benchmarks, the error measure, the tests and what would count as success.

On the evaluation set (648 daily forecasts, November 2022 to June 2025) the three main models had 23% to 34% lower error than the simple benchmark. The best of them, EGARCH, was 14% below the VIX. None of these gaps is statistically significant after I correct for the six planned tests: the sample holds only about 31 independent months, and almost all of the advantage came from two turbulent episodes. By the rule fixed in advance the verdict is **reject**: the models are not shown to add forecasting value over a free benchmark.

The trading test ran on the simple benchmark, as the protocol required once no model had passed. The registered rule lost money. Selling volatility every month earned a premium, but it gave most of it back in a single month.

The final assessment on later data did not change this result. Against the simple benchmark the models were again better and again not significantly so. Against the VIX the answer depended on the period. Over a calm year the models beat the VIX as quoted, significantly, because the VIX sat above realized volatility almost all year. Over the turbulent months after it, which had never been downloaded before, the VIX was the best forecast of all.

I also ran a registered secondary analysis that forecasts the VIX itself one month ahead, which is what the project brief literally asked for. ARIMA and a regression on the VIX's own history had about 11% lower RMSE than assuming no change, and gradient boosting had about 11% higher. None of the differences in squared error is statistically significant.

The VIX is a middling forecast as quoted and one of the best once I rescale it for its upward bias. The rescaled VIX is the only forecast in the top five on QLIKE in every sample. Also, no model added measurable positive information to the VIX, while the VIX added information to most forecasts built from past volatility. Adding option-market features to one such model lowered its error, though not significantly after correction (Section 7).

## 1. The Question

**Research question.** Can classical time-series models (ARIMA, GARCH) and machine-learning models (HAR-RV, gradient boosting) forecast S&P 500 realized volatility over the next 21 trading days more accurately than naive benchmarks (random walk, historical mean, EWMA) and the market's own forecast, the VIX, and if so, is the improvement large enough to trade profitably on the gap between implied and realized volatility, net of costs?

The project brief asked for forecasts of implied volatility. My target is *realized* volatility. Implied volatility is the benchmark, a model input and the price traded in the final test. The VIX is itself a forecast of realized volatility over the next 30 days, so forecasting the VIX would be forecasting a forecast. What an options desk needs to know is whether implied volatility is high or low relative to what will be realized. That is the comparison I make here.

The protocol also registered a secondary analysis that follows the brief's wording: forecasts of the VIX itself 21 trading days ahead. I report it in Section 10, and no verdict depends on it.

I use a horizon of 21 trading days because it is approximately the VIX's 30-calendar-day window: 21 trading days are 29 to 33 calendar days. This means the models and the VIX forecast about the same quantity.

## 2. Data

I use daily closes from Yahoo Finance, in one snapshot with values through 2026-07-23 (2026-07-17 for the VIX3M). The snapshot is kept unchanged, and its checksums are in the repository.

| Series | Starts | Role |
|---|---|---|
| S&P 500 index | 1990 | Realized volatility is computed from its daily log returns |
| VIX | 1990 | 30-day implied volatility: the market's forecast and the benchmark |
| VIX3M | 2006 | 3-month implied volatility: the slope of the term structure |
| VVIX | 2007 | Volatility of the VIX |

The sample is split by date, and the same split governs every analysis reported here:

| Set | Forecast dates | Used for |
|---|---|---|
| Training | 1990-01 to 2022-11-18 | Exploration, model design and tuning (notebooks 01-05) |
| Evaluation | 2022-11-21 to 2025-06-24 (648 forecasts) | The one comparison of every forecast (notebook 06), the trading test (07) and the secondary analysis of the VIX level (09) |
| Test | 2025-07-25 to 2026-06-23 (229 forecasts) | A final check, run once (notebook 08) |
| Later observations | 2026-07-24 to 2026-11-04 (73 forecasts) | Downloaded for the first time in notebook 08 and scored once |

## 3. What Is Forecast and How It Is Scored

**Target.** Realized volatility is the standard deviation of the last 21 daily log returns, annualized and in percent, so it is on the same scale as the VIX. One unit on that scale is called a vol point below. The target on day *t* is the realized volatility of days *t*+1 to *t*+21. A forecast made on day *t* may use only information dated *t* or earlier.

**Overlapping targets.** Targets on neighboring days share 20 of their 21 returns. This has two consequences that shape the whole design. First, a training row whose 21-day window reaches past a cutoff date would leak the future, so I drop the last 21 rows before every cutoff. Second, 648 daily forecasts are far fewer independent observations than they look. They amount to about 31 non-overlapping months. So all my statistical tests use standard errors that allow for the overlap.

**Benchmarks.** Three naive forecasts need no model: the random walk (next month equals last month), the long-run average, and the EWMA, which is an average of past squared returns whose weights fade by 6% a day (the RiskMetrics rule). The fourth benchmark is the VIX. On the training set the EWMA was the best naive forecast on every measure. The registered rule takes the naive forecast with the lowest QLIKE, so I fixed the EWMA in advance as the one the models must beat.

**Error measure.** The main measure is QLIKE, computed on variance (the square of volatility):

QLIKE = *v*/*q* - ln(*v*/*q*) - 1, with *v* the realized variance and *q* the forecast variance.

It is zero for a perfect forecast and lower is better. I chose it for two reasons. First, it penalizes forecasts that are too low more than forecasts that are too high, which is the costly error for someone selling options. Second, realized volatility is only a noisy measurement of true volatility, and every forecast is scored against that noisy number. QLIKE is one of the few measures whose ranking of forecasts survives that noise (Patton, 2011). This means that the forecast that would win against true volatility also wins, on average, against the noisy measurement. RMSE, MAE and MAPE, the measures named in the brief, do not have this property (notebook 02, Part 4). They are reported beside QLIKE in the score tables.

## 4. Rules Fixed in Advance

The comparison is a pre-registered study. I froze the protocol (`reports/preregistration.md`) in the repository's first commit, before the comparison was run. Later changes are dated amendments, never edits. The protocol also discloses earlier looks at the later data. In August and early September 2026, before the protocol was written, the exploratory tests and plots were computed on the full sample, and two static forecasts (ARIMA and EGARCH, made from a single date) were scored over a period that covers the evaluation and test sets. Two design choices followed from those results: adding the naive benchmarks and adding QLIKE. No model was fit or tuned on those data.

**Design.** I fix each model's settings on the training set. In the evaluation set the model is refit every 21 trading days on all data available at that date, and it makes a forecast every day in between.

**Primary models.** I test three models formally: EGARCH, HAR-RV and gradient boosting. Each is tested against the EWMA and against the VIX. That is six tests in all, with the Holm correction for making six tests instead of one. Six tests give six chances of a lucky result, so Holm's method adjusts the p-values: the smallest is multiplied by 6, the next by 5, and so on down to 1. The adjusted values never decrease from the smallest raw p-value to the largest, and they are capped at 1. Everything else is reported as description.

**Four verdicts.**

1. *Beats the naive benchmark:* QLIKE at least 10% below the EWMA's, and a Diebold-Mariano test (is the difference in average error more than chance?) with a corrected p-value below 0.05.
2. *Beats the VIX:* the same against the VIX. This is the question in the title.
3. *Adds information beyond the VIX:* in a regression of realized variance on the VIX's forecast and the model's forecast together, the model's coefficient is statistically significant.
4. *Economic value:* a trading rule built on the forecast does better than selling volatility every month.

**Abandon rule.** If no model meets verdict 1, the trading test runs on the EWMA instead of a model and the study's verdict is "reject".

**Power, stated in advance.** A calculation on the training set showed that with about 31 independent months I could detect only large gaps: about 30% of the benchmark's QLIKE between two naive forecasts and 57% to 68% in comparisons with the VIX. So the protocol says that a result that is not significant is reported with its confidence interval and is not read as proof of no difference.

**Amendments.** Three dated amendments followed the freeze. On 2026-11-29, before any machine-learning model was fit, I added a second way of cross-validating (purged k-fold, described in Section 6.3) as a robustness check. I made two more on 2026-12-05, after model development and before the evaluation run. (1) Every model that is estimated at the 21-day horizon is trained by minimizing QLIKE, the measure it is scored on, instead of squared error. The earlier fits are kept in the score tables for comparison. (2) A follow-up check scheduled for 2027, on forecasts made after the freeze, was replaced by a one-time check, in notebook 08, on the months after the data snapshot, which had not been downloaded before. The protocol gives the reason: the project is finalized in December 2026 and is not updated afterwards. A dated note of 2026-12-06, written before notebook 08 was run, corrects the snapshot's dates: the files were created on 2026-07-25, not 2026-07-24, and their last values are dated 2026-07-23 (2026-07-17 for the VIX3M). It changes no rule and no result. A second note of the same date, written before notebook 09 was run, fixes the settings of the secondary analysis of the VIX level (Section 10).

## 5. Exploratory Analysis (Notebook 01)

Three facts about the training set motivate the design.

- **Volatility is persistent and clusters.** Calm and turbulent periods come in runs, and the VIX's autocorrelation is still 0.56 at a lag of 63 trading days. This persistence is what makes forecasting volatility possible.
- **Implied volatility sits above realized volatility.** The VIX averages about 4 points above the volatility realized over the following 21 days, roughly the period it forecasts, and is above it on 85% of days. Measured on the same day the gap is the same size, so it is not a timing effect. Option buyers pay a premium for protection, the *variance risk premium*, so as a forecast the VIX is biased upward.
- **Returns have fat tails and a longer left tail** (skewness -0.40, excess kurtosis 10.7). A seller of volatility collects a small premium most of the time and occasionally loses a great deal.

![VIX and realized volatility on the training set](figures/01_implied_vs_realized.png)

*The VIX and realized volatility, 1990-2022. Top: as observed on the same date. Bottom: the VIX against the volatility realized over the following 21 days, roughly the period it forecasts.*

## 6. Models

### 6.1 ARIMA (Notebook 03)

ARIMA models a series as a combination of its own past values and past forecast errors. I fit it to the logarithm of realized volatility, which is closer to symmetric.

- **Stationarity.** The two tests disagree. A series with a unit root behaves like a random walk: a shock moves its level for good, and there is no mean to return to. The ADF test rejects a unit root, which argues against differencing. The KPSS test inside the order-selection routine has the opposite null hypothesis, and it rejects stationarity (statistic 1.80 against a 5% critical value of 0.46), which argues for differencing. Both results are common for a very persistent series. I differenced the series once, following the routine's choice.
- **Order selection.** The default stepwise search stopped at ARIMA(3,1,3). Its AR and MA coefficients nearly mirrored each other, a sign that they may cancel. An exhaustive search over about 120 candidates chose ARIMA(6,1,7) by AIC.
- **Diagnostics.** The residuals keep a little linear autocorrelation (Ljung-Box p = 0.034) and clear volatility clustering. ARIMA does not model that clustering, which is why I move to the GARCH family.
- **Forecasts.** The forecast path flattens within about two to three weeks, so on its own ARIMA has little to say about a full month ahead.

### 6.2 GARCH Family (Notebook 04)

GARCH models the variance of daily returns directly: today's variance is a constant plus a weight on yesterday's squared shock (the return less its mean) and a weight on yesterday's variance. I fit three versions by maximum likelihood.

- **GARCH(1,1):** persistence 0.986. The persistence is the sum of the two weights. Each day further ahead, the expected gap between the variance and its long-run level is multiplied by it. So a shock to variance fades slowly (half-life about 49 days).
- **GJR-GARCH and EGARCH** let falls in the index raise variance more than rises of the same size (the leverage effect). Both find it, strongly.
- **Selection.** EGARCH has the lowest AIC of the three, so I named it the family's primary model before the evaluation. The `arch` library offers no analytic multi-step forecast for EGARCH (notebook 04, Part 8), so I make a 21-day forecast by simulating 1,000 return paths and computing the target on each.

### 6.3 Machine-Learning Models (Notebook 05)

These models are trained directly on the target. The features are known on day *t*, and the label is the next 21 days' volatility.

- **HAR-RV** (Corsi, 2009): a regression on volatility over the last day, week and month. The monthly window carries most of the weight.
- **Lasso-HAR:** the same with eight windows and a penalty that can drop the ones that do not help.
- **Gradient boosting:** many small decision trees added together, on 13 features. Four of them are implied-vol features, which come from option prices: the VIX, the VIX minus realized volatility, the VIX3M - VIX slope and the VVIX. A second version without the implied-vol features measures how much they contribute.

The VIX minus realized volatility uses the 21-day window of realized volatility, which is also a feature. It is a column of its own because a tree splits on one column at a time, and a split on the difference is not a split on the VIX or on realized volatility alone. I counted the splits of the fitted trees in a separate run of the same fits (decisions log, "`vix - rv` stays in the boosting models"). The refits behind the boosting forecasts of Sections 7 and 9 never split on it. The combination with estimated weights (Section 6.4) uses boosting forecasts for the years before the evaluation set, and 17 of the 159 refits behind those forecasts split on it. The boosting model for the VIX level (Section 10) splits on it in every refit.

I chose the settings by cross-validation that only ever trains on earlier data and tests on later data, with the 21-row gap described above. The protocol gives the reason for forward-only folds: every model-selection decision needs forecasts that were available at each date. Two further checks guard against fooling myself. First, the choice of settings is nested inside each training fold: the settings are chosen again inside each fold, from its training rows only. Choosing them on the rows that are then scored made boosting look 16% better than it was. Second, I rechecked the ranking under a second way of cutting the data, purged k-fold. It splits the training set into five blocks and scores each block with a model trained on the other four, before and after it. The training rows near the block's edges are removed, so that no information leaks across them.

The models are compared on out-of-fold predictions. An out-of-fold prediction for a row comes from a model that did not train on that row. In the forward-only folds, that model trained only on earlier rows. On the training set, out of fold, the VIX had the lowest QLIKE (0.421), ahead of HAR-RV (0.464), Lasso-HAR (0.497) and boosting (0.526). The EWMA scored 0.592. So no model beat the VIX in development.

### 6.4 Two Further Forecasts

- **Calibrated VIX:** the VIX rescaled by a line fit on past data, to remove its upward bias.
- **Combinations** of HAR-RV, boosting, EGARCH and the VIX, with equal weights and with weights estimated on past forecasts.

## 7. Results on the Evaluation Set (Notebook 06)

I ran notebook 06 once for the results, from committed code. I ran it a second time on 2026-12-09 to correct the titles of one figure. I ran it a third time on 2026-12-23, after I removed one column from the larger model of the Clark-West test because it was an exact linear combination of two others. It is the only change I made to notebook 06's code that produces a number after I saw the results. After each of the two later runs every printed number is identical (decisions log, 2026-12-09 and 2026-12-23).

| Forecast | Role | QLIKE | RMSE | MAE | MAPE |
|---|---|---|---|---|---|
| GJR-GARCH | secondary | 0.2396 | 6.43 | 3.87 | 25.6% |
| EGARCH | **primary** | 0.2434 | 6.14 | 3.92 | 27.5% |
| Combination, estimated weights | secondary | 0.2535 | 6.59 | 4.69 | 35.1% |
| Combination, equal weights | secondary | 0.2587 | 6.82 | 4.66 | 34.3% |
| Calibrated VIX | benchmark | 0.2609 | 6.32 | 3.76 | 26.0% |
| Gradient boosting | **primary** | 0.2650 | 6.93 | 4.49 | 32.7% |
| Gradient boosting, squared-error fit | comparison | 0.2700 | 6.97 | 3.95 | 26.0% |
| GARCH(1,1) | secondary | 0.2790 | 7.12 | 4.30 | 29.6% |
| Gradient boosting without implied-vol features | secondary | 0.2806 | 7.17 | 4.85 | 36.1% |
| VIX | benchmark | 0.2837 | 7.14 | 5.34 | 40.7% |
| HAR-RV | **primary** | 0.2848 | 7.68 | 4.91 | 35.1% |
| Calibrated VIX, least-squares fit | comparison | 0.2860 | 6.44 | 3.82 | 25.2% |
| HAR-RV, least-squares fit | comparison | 0.2879 | 6.93 | 4.32 | 29.8% |
| Lasso-HAR | secondary | 0.2961 | 7.65 | 4.95 | 35.7% |
| Lasso-HAR, squared-error fit | comparison | 0.2990 | 6.97 | 4.33 | 30.0% |
| ARIMA(6,1,7) | secondary | 0.3447 | 7.72 | 5.79 | 42.8% |
| EWMA | benchmark (locked comparator) | 0.3686 | 8.01 | 5.03 | 34.2% |
| Expanding mean | benchmark | 0.3794 | 7.19 | 4.69 | 35.8% |
| Random walk | benchmark | 0.4295 | 8.35 | 5.07 | 33.4% |
| ARIMA(6,1,7), maximum-likelihood fit | comparison | 0.4356 | 8.45 | 5.05 | 33.3% |

*648 forecasts, 2022-11-21 to 2025-06-24, sorted by QLIKE. Lower is better for all four measures. RMSE and MAE are in vol points. "Comparison" rows are the fits the models had before the amendment of 2026-12-05. GJR-GARCH and GARCH(1,1) are not named in the protocol; they were added as descriptive rows before the run.*

**The verdicts.**

| Primary model | QLIKE below the EWMA | p, corrected | QLIKE below the VIX | p, corrected | Weight beside the VIX (p) |
|---|---|---|---|---|---|
| EGARCH | 34.0% | 0.12 | 14.2% | 0.49 | 1.08 (0.23) |
| Gradient boosting | 28.1% | 0.33 | 6.6% | 0.98 | -0.25 (0.23) |
| HAR-RV | 22.7% | 0.34 | -0.4% | 0.98 | -0.07 (0.40) |

*The "p, corrected" columns hold the p-values after the Holm correction for the six tests. The last column is the model's weight in the regression of verdict 3, with its p-value in brackets. Either sign would meet verdict 3 if it were significant. A negative weight means that the model's departures from the VIX tend to point the wrong way (notebook 06, Part 6).*

All three models clear the 10% threshold against the EWMA and none clears the test, so **no model meets verdict 1**. None meets verdict 2 or verdict 3. So by the abandon rule the trading test runs on the EWMA, and the study's verdict is **reject**.

**Why large gaps are not significant.** EGARCH's 34% advantage over the EWMA has a p-value of 0.020 on its own and 0.12 after the correction for six tests. The 95% interval for the gap is for the single test, before the correction, so it goes with the p-value of 0.020 and excludes zero. The interval is wide (-0.23 to -0.02 in QLIKE units, against a benchmark level of 0.37). The second figure below shows the reason. Until June 2024 every model was level with the EWMA or behind it. The whole advantage was earned around the volatility spike of August 2024 and in the first half of 2025. A difference that rests on two episodes cannot be separated from chance with 31 independent months. This was the risk the power calculation had flagged.

![Forecasts against the target on the evaluation set](figures/06_forecasts_vs_target.png)

*Forecast (orange) against the realized volatility of the following 21 days (blue). Every forecast reacts after a spike has started; none anticipates one.*

![Cumulative QLIKE advantage over the EWMA](figures/06_cumulative_qlike_advantage.png)

*Running total of each forecast's QLIKE advantage over the EWMA. A rising line means the forecast is ahead.*

**No forecast is best on every measure.** GJR-GARCH has the lowest QLIKE, EGARCH the lowest RMSE and the calibrated VIX the lowest MAE. These three are the only forecasts in the top five on all four measures. GJR-GARCH was not one of the three models named in advance, so its result is a description. Across all 22 comparisons reported, its p-value against the EWMA (0.006) would be about 0.13 after correction.

**The verdict against the EWMA depends on which GARCH model was named.** EGARCH and GJR-GARCH are 1.6% apart in QLIKE. If I had named GJR-GARCH in place of EGARCH, its corrected p-value would be about 0.035 and verdict 1 would be met. If I had named all three GARCH models, it would be about 0.058. I chose EGARCH on training data (lowest AIC) before the evaluation, so the registered result stands. So against the EWMA the GARCH family is at the border of significance. The answer on the VIX does not depend on the choice: neither model beats it (p = 0.135 and 0.163 before correction) or adds information beyond it.

**The VIX.** As quoted, the VIX is tenth of twenty on QLIKE and second to last on MAE, because it sits above realized volatility most of the time. Rescaled, it is in the top five on every measure. In the regressions behind verdict 3 the VIX keeps a weight that is significant before correction beside 14 of the 17 forecasts, and there the other forecast's weight is negative and not significant. The exceptions are EGARCH, GJR-GARCH and the estimated combination. Beside EGARCH the weights are 1.08 for EGARCH and -0.12 for the VIX, and neither is significant. In the other direction, adding three implied-vol features (the VIX, the VIX3M - VIX slope and the VVIX) to a least-squares HAR-RV lowers its RMSE from 6.99 to 6.28. The fourth implied-vol feature of boosting, the VIX minus realized volatility, is left out of this regression, because it is the VIX minus a column that HAR-RV already has. The Clark-West test compares a model with a larger model that contains it. It corrects for the estimation noise that the extra coefficients add to the larger model's squared error. Its one-sided p-value is 0.008 before any correction for the number of tests. Counted with the 22 comparisons against the EWMA and the VIX, it would be about 0.18 after correction. Counted as a seventh test beside the six primary ones, it would be about 0.06. So this test alone is not significant after correction. The regressions above are the stronger evidence. Thirteen of the 17 forecasts use no option prices. Beside eleven of the thirteen the VIX's weight has a p-value of 0.0023 or less, and it stays significant after a Holm correction across the 17 regressions. The other two are EGARCH and GJR-GARCH. Beside the four forecasts that use option prices (the two boosting fits with implied-vol features and the two combinations) the VIX's weight is not significant after that correction. So option prices add information to most forecasts built from past volatility, and no single model built from past volatility is shown to improve on option prices. One secondary result points the other way. A combination with about half its weight on EGARCH and half on the VIX had a QLIKE 10.7% below the VIX's (p = 0.012 before correction, about 0.26 once corrected for the 22 comparisons reported). I would test this on new data before I call it a finding.

**Training on the scoring measure helped a little, and not significantly.** Each of the five forecasts trained by QLIKE scored better on QLIKE than its earlier fit (by 1% to 2% for HAR-RV, Lasso-HAR and boosting, 9% for the calibrated VIX and 21% for ARIMA). None of the differences is statistically significant. For boosting the two fits also differ in estimator, not only in loss (notebook 05, Part 6).

**When the models help.** In the calm period from November 2022 to the end of 2023 the EWMA beat all three primary models. EGARCH's first place among the primary models comes from days when the VIX is above its one-year median. On calm days the calibrated VIX and boosting are the best of the eleven forecasts in that split.

**Calibration.** EGARCH, the calibrated VIX and the estimated combination pass a test of unbiasedness (Mincer-Zarnowitz). Every other forecast fails it before correction. After a Holm correction across the 20 regressions, one for each forecast, 12 of those 17 still fail it, and the raw VIX (p = 0.045 before, about 0.18 after) is not among them. The test regresses realized variance on the forecast variance and asks whether the intercept is 0 and the slope is 1, jointly. HAR-RV, Lasso-HAR, boosting, GARCH(1,1) and ARIMA overreact: they forecast high volatility after a spike has already happened. Also the 95% intervals simulated by the GARCH models contained the outcome about 90% of the time overall and only 64% to 78% of the time in the first half of 2025. The paths are simulated with the parameters of the latest refit held fixed, so the intervals carry the uncertainty of future shocks only, not the uncertainty of the estimates.

## 8. Trading Test (Notebook 07)

Under the abandon rule the registered trading rule ran on the EWMA forecast, not on a model. So this section says nothing for or against the models as trading signals.

**The rule.** Every 21 trading days (a "month" below; 31 months in all) the rule takes at most one position in a one-month variance swap struck at the VIX. A variance swap is a contract on the variance the index realizes over a fixed period: the seller receives the strike agreed at the start and pays the realized variance at the end. The rule sells variance when the VIX is high relative to the forecast (the gap between implied and forecast variance is above its median on the training set). The protocol gives the reason for a threshold above zero: the gap is positive on most days because of the variance risk premium, so selling whenever it is positive would mean selling almost every month. The rule buys when the forecast is above the VIX, and it stays flat otherwise. I charge a cost of 0.65 vol points on every position, which is half the median bid-ask spread of one-month variance swap rates reported by Van Tassel (2022). Those rates are synthetic, built from S&P 500 option quotes, and are not dealer quotes for actual swaps. Profit and loss is in variance points (vol points squared). For example, selling at a VIX of 20 and realizing a volatility of 15 earns 400 - 225 = 175 before costs.

| Strategy | Positions | Total P&L | Sharpe ratio | Months with a gain | Worst month |
|---|---|---|---|---|---|
| Registered rule on the EWMA | 10 short, 7 long, 14 flat | -1,613 | -0.51 | 8 of 17 | -1,834 |
| Sell every month | 31 short | +807 | 0.25 | 25 of 31 | -1,834 |
| Sell when the VIX is above its one-year median | 12 short, 19 flat | -814 | -0.26 | 9 of 12 | -1,834 |

![The VIX, the EWMA forecast and the positions (top); cumulative profit and loss of the three strategies (bottom)](figures/07_trading_test.png)

*Top: the VIX, the EWMA forecast and the positions the rule took. Bottom: cumulative profit and loss of the three strategies, in variance points.*

**Verdict 4 is not met.** Month by month the rule earned 78 variance points less than selling every month, with a standard error of 27.

- **Where the rule lost.** All seven long positions lost money. The rule buys when the EWMA is above the VIX, which happens in the weeks after volatility has jumped. The EWMA is an average of the past and is still high, while volatility is already falling. Also, in the 14 months it stayed flat, selling would have earned about 600.
- **What selling earns and what it risks.** Selling every month gained in 25 of 31 months, because the VIX is usually above the volatility that follows. That difference is the variance risk premium, the price buyers of options pay for protection. But one month, entered on 2025-03-28, lost 1,834, which is more than twice the gain of the whole sample. The rule was short in that month too.
- **Costs decide the sign.** Selling every month earns 1,482 with no cost, 807 at the registered cost, 159 at twice that cost and loses 510 at a cost of 2.0 vol points. The other two strategies lose at every cost, including zero.
- **How far to trust it.** With 31 months a Sharpe ratio is known only to within about 1.2 either way, so I cannot tell any of the three apart from zero. By the reading fixed in advance, the gain from selling every month is payment for carrying risk, not forecasting skill.

## 9. Final Assessment (Notebook 08)

I rolled the frozen models once through two samples that no earlier notebook used. The verdicts were fixed on the evaluation set, so these results are for comparison, and I report them whatever they show.

- **The test set:** 229 daily forecasts from 2025-07-25 to 2026-06-23, about 11 independent months, in a calm year. Its dates had been looked at in early drafts, before the protocol existed: the exploratory tests and plots were computed on the full sample, and two static forecasts were scored over a period that includes them (Section 4).
- **The later observations:** 73 forecasts from 2026-07-24 to 2026-11-04, three to four independent months, in a turbulent stretch. Their outcomes were downloaded for the first time on the day of the run, so they are the only data in the study that had never been examined. The download changed no earlier value.

| Forecast | Evaluation set | Test set | Later observations | Test set and later |
|---|---|---|---|---|
| EGARCH | 0.2434 (2) | 0.1794 (7) | 0.4759 (7) | 0.2511 (7) |
| HAR-RV | 0.2848 (11) | 0.1866 (13) | 0.6115 (12) | 0.2893 (12) |
| Boosting | 0.2650 (6) | 0.1654 (5) | 0.4639 (6) | 0.2376 (4) |
| GJR-GARCH | 0.2396 (1) | 0.1643 (4) | 0.5486 (10) | 0.2572 (9) |
| Calibrated VIX | 0.2609 (5) | 0.1625 (3) | 0.4033 (3) | 0.2207 (3) |
| VIX | 0.2837 (10) | 0.2912 (18) | 0.3629 (1) | 0.3085 (16) |
| EWMA | 0.3686 (17) | 0.2358 (17) | 1.1053 (18) | 0.4460 (18) |

*QLIKE, with the rank among the twenty forecasts in brackets.*

I cannot compare levels across samples, because they depend on how turbulent the period was. I can compare ranks.

![The three primary models and the VIX against the target on the test set](figures/08_forecasts_vs_target_test.png)

*Forecast (orange) against the realized volatility of the following 21 days (blue) on the test set. The bottom panel is the VIX.*

**Against the EWMA the picture is the same in every sample.** The three models' QLIKE is 21% to 30% below the EWMA's on the test set, 45% to 58% below on the later observations and 35% to 47% below on both together. None of these differences is significant (p-values of 0.15 to 0.36).

**Against the VIX the answer depends on the period.**

- **Calm test set:** the three models are 36% to 43% below the raw VIX, and all three differences are significant after correction (p = 0.025, 0.004 and below 0.0001). On that sample alone the criterion of verdict 2 would be met.
- **Why:** the VIX's upward bias. It stayed above the volatility that followed almost all year (bottom panel above), so even forecasts with no skill beat it. The long-run average and the EWMA both have a lower QLIKE than the raw VIX. Rescaled for its bias, the VIX is third, ahead of all three models.
- **Turbulent later observations:** the raw VIX is the best of the twenty forecasts, and the models are 28% to 69% above it.
- **Both together:** no model differs significantly from the VIX (6% to 23% lower, p-values of 0.15 to 0.81).

**What held up.** Two forecasts are in the top six in all three samples: the calibrated VIX (5th, 3rd, 3rd) and boosting (6th, 5th, 6th), whose two most important inputs are the VIX and the slope of its term structure. The EWMA, the random walk and ARIMA by maximum likelihood are in the bottom four in all three. GJR-GARCH went from 1st to 4th to 10th, and EGARCH from 2nd to 7th to 7th.

**The estimation amendment.** Fitting by QLIKE was the better choice in every sample for ARIMA, HAR-RV and Lasso-HAR, by a wide margin only for ARIMA. For boosting, whose two fits also differ in estimator (Section 7), it was better in two samples and significantly worse on the test set. There the squared-error fit has the lowest QLIKE of all twenty forecasts (0.126 against 0.165). The p-value of that difference is 0.0065 before correction. It is about 0.03 after a Holm correction across the five forecasts trained by QLIKE, each compared with its earlier fit on the test set.

**Bias and trading on the test set.** No forecast passes the test of unbiasedness there. The forecasts jump after a spike, and volatility then fell back. Beside the VIX every model's coefficient is significant and negative, so the models add no positive information to it. The trading rule on the EWMA earned 1,188 variance points in 11 months, against 1,591 for selling every month, which gained in 10 of the 11.

## 10. Secondary Analysis: Forecasting the VIX (Notebook 09)

The brief asked for forecasts of implied volatility, and the protocol registered them as a secondary analysis: the VIX itself 21 trading days ahead, from a random walk, ARIMA, a HAR-style regression on the VIX and gradient boosting, scored by RMSE and MAE on the evaluation set. The protocol named the models, the scoring, the window and the rolling framework. I carried the models' settings over from the primary analysis by rule (the order search of notebook 03, the features and grid of notebook 05). I fixed them in a dated note. Every choice was then made on the training set, inside a notebook that I ran once. (I executed notebooks 06 and 09 a second time on 2026-12-09 to correct two figure labels, and notebook 06 a third time on 2026-12-23 after I removed a redundant column from the Clark-West test. Every printed number is identical.)

| Forecast | RMSE | MAE | MAPE | RMSE against the random walk |
|---|---|---|---|---|
| ARIMA(5,1,10) on the log of the VIX | 4.36 | 2.99 | 16.4% | 11.5% lower |
| HAR on the VIX | 4.39 | 3.01 | 16.9% | 10.9% lower |
| Random walk | 4.93 | 3.22 | 17.6% | |
| Gradient boosting | 5.46 | 3.57 | 20.2% | 10.8% higher |

*648 forecasts, 2022-11-21 to 2025-06-24. RMSE and MAE are in VIX points. The random walk is the forecast that the VIX stays where it is.*

![Each forecast against the VIX 21 trading days later, on the evaluation set](figures/09_vix_level_forecasts.png)

*Each forecast (orange) against the VIX 21 trading days later (red).*

- **The two models built on the VIX's own history did better than "no change", and boosting did worse.** ARIMA and the HAR regression had about 11% lower RMSE than the random walk, and boosting about 11% higher.
- **The differences in squared error are not statistically significant.** In a Diebold-Mariano test on squared errors against the random walk the p-values are 0.23 for ARIMA, 0.11 for HAR and 0.33 for boosting, uncorrected. I did not test absolute errors. The test was not registered for this analysis. I added it before the run as a description. As in the rest of the study, the sample holds about 31 independent months.
- **Where the difference shows.** In the figure, after the spikes of August 2024 and April 2025 the random walk carries the spiked level forward, while the VIX a month later had fallen back. ARIMA and HAR forecast part of that fall. No forecast anticipated either spike.
- **How far to trust it.** The chosen ARIMA order is at the edge of the search (10 MA terms, the largest allowed), a much smaller order is within 5 AIC points of it, and 12 of its 31 refits reported a convergence warning. I fixed the settings after the primary results were known. The result changes no verdict.

## 11. Conclusion

**I could not show that the models beat the VIX. The answer is different for the VIX as quoted and for the VIX rescaled.**

- **As quoted, the VIX is a biased forecast.** It includes a premium, so it sits above the volatility that follows most of the time. Over the calm test year it lost even to two forecasts with no skill, the long-run average and the EWMA. Over the turbulent months after it, it was the best of the twenty forecasts. The models' record against it follows the period: at most 14% better on the evaluation set (not significant), significantly better on the calm test set, and worse on the turbulent months after it.
- **Rescaled for that bias, the VIX is as good as any model.** The calibrated VIX is the only forecast in the top five on QLIKE in every sample, and no model added measurable positive information to the VIX.
- **The models look better than a free benchmark, but I could not prove it.** The three registered models had 21% to 58% lower error than the EWMA in every sample, and in none is the gap statistically significant after the planned correction. Also, on the evaluation set the outcome turned on which of two nearly identical GARCH models had been named in advance.
- **A simple timing rule lost value.** I ran it on the EWMA, as the protocol required once no model had passed. The trading rule lost money where selling volatility every month earned a premium, and that premium can be wiped out by a single month.
- **Forecasting the VIX itself gave the same kind of answer.** One month ahead, the two models built on the VIX's own history had about 11% lower RMSE than "no change" and boosting about 11% higher, and none of the differences in squared error is statistically significant.

**Verdict, by the rule fixed in advance: reject.** Do not deploy these models as an improvement on free forecasts on the strength of this evidence. Option-market information, corrected for its bias, is the benchmark to beat. Also, a sample of this size is too small to tell a 30% improvement from luck.

## 12. Limitations

- **Sample size.** About 31 independent months in the evaluation set. The design could detect only large differences, and the result depends heavily on two episodes.
- **One index, one horizon, daily data.** Realized volatility from daily closes is a noisy measurement. Intraday data would give a better target and better features.
- **Timing.** The VIX closes at 4:15pm and the index at 4:00pm, so the VIX carries 15 minutes of the period it forecasts. The comparison uses the data as published and is not a 4:00pm trading signal.
- **The estimation amendment** was made after I had seen the training-set results with squared-error fits, though before the evaluation comparison (notebook 06) was run. This is why I keep the earlier fits beside the new ones in the score tables: the difference between the two rows shows what the change did.
- **The evaluation and test sets are not untouched.** Before the protocol existed, exploratory statistics were computed on the full sample and two static forecasts were scored over a period that included both sets. This is disclosed in the protocol. Also the months after the snapshot are reported separately, because they are the only data never examined.
- **The final samples are small.** About 11 independent months in the test set and three to four after it. The significant result against the VIX on the test set rests on one calm year.
- **The Clark-West test is one secondary test.** It is registered, but it is not one of the six corrected tests. The protocol sets no correction for it, so the two sets of tests I count it with are my choice, made after the results. Section 7 corrects the p-values of GJR-GARCH and the estimated combination for the 22 comparisons against the EWMA and the VIX. Counted with those 22, the Clark-West p-value of 0.008 would be about 0.18. As a seventh test beside the six primary ones it would be about 0.06. The p-value of 0.008 comes from the normal distribution, which for this test is an approximation (Clark and West, 2007). The test's standard error allows for the overlap of the 21-day windows by letting each day's difference be correlated with the 21 days before it. The six primary tests were also checked with 42 days in place of 21, and this test was not. It measures squared error on the volatility scale, not QLIKE.
- **The trading test is a proxy:** variance swaps struck at the VIX with an assumed cost, with no executable quotes, margin or hedging.
- **Choice of the GARCH model.** I named EGARCH by AIC, which measures one-day fit inside the training set. Choosing by 21-day out-of-fold QLIKE, as I did for the machine-learning models, would have matched the study's own yardstick. Verdict 1 is sensitive to this choice (Section 7).
- **Model scope.** Normal shocks in the GARCH models, no neural networks, no regime-switching or stochastic-volatility models, no data beyond prices and implied-volatility indices.
- **The secondary analysis of the VIX level had its settings fixed late.** The protocol named its models, its scoring, the window and the rolling framework, and none of the models' settings. I carried them over from the primary analysis by rule and committed them before its run, but after the primary results were known. It is outside the four verdicts by design.

## 13. References

- Clark, T. E., and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291-311.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174-196.
- J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document*, Fourth Edition.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246-256.
- Van Tassel, P. (2022). Equity volatility term premia. Federal Reserve Bank of New York Staff Reports, No. 867.

The protocol and my logs are in `reports/preregistration.md`, `reports/decisions_log.md`, `reports/findings_log.md` and `reports/experiments.md`.
