# Implied vs. Realized Volatility: Can Time-Series and ML Models Beat the VIX?

*Draft. Every registered analysis has been run except the secondary analysis of the VIX level (see `reports/decisions_log.md`).*

## Summary

The project asks whether statistical and machine-learning models can forecast the S&P 500's volatility over the next month better than simple rules, and better than the VIX, the forecast built into option prices. Every rule of the comparison was written down and committed before the comparison was run: the target, the benchmarks, the error measure, the tests and what would count as success.

On the evaluation set (648 daily forecasts, November 2022 to June 2025) the three main models had 23% to 34% lower error than the simple benchmark, and the best of them, EGARCH, was 14% below the VIX. None of these gaps is statistically significant after correcting for the six planned tests: the sample holds only about 31 independent months, and almost all of the advantage came from two turbulent episodes. By the rule fixed in advance the verdict is **reject**: the models are not shown to add forecasting value over a free benchmark.

The trading test ran on the simple benchmark, as the protocol required once no model had passed. The registered rule lost money, while selling volatility every month earned a premium and gave most of it back in a single month.

The final assessment on later data kept this result and sharpened it. Against the simple benchmark the models were again better and again not significantly so. Against the VIX the answer depended on the period. Over a calm year the models beat the VIX as quoted, significantly, because the VIX sat above realized volatility all year. Over the turbulent months after it, which had never been downloaded before, the VIX was the best forecast of all.

Two things came out clearly. The VIX is a middling forecast as quoted and one of the best once rescaled for its upward bias: the rescaled VIX is the only forecast in the top five in every sample. And no model added measurable positive information to it, while option-market information did improve a model built on past volatility.

## 1. The Question

**Research question.** Can classical time-series models (ARIMA, GARCH) and machine-learning models (HAR-RV, gradient boosting) forecast S&P 500 realized volatility over the next 21 trading days more accurately than naive benchmarks (random walk, historical mean, EWMA) and the market's own forecast, the VIX, and if so, is the improvement large enough to trade profitably on the gap between implied and realized volatility, net of costs?

The project brief asked for forecasts of implied volatility. The target here is *realized* volatility, with implied volatility as the benchmark, as a model input and as the price traded in the final test. The VIX is itself a forecast of realized volatility over the next 30 days, so forecasting the VIX would be forecasting a forecast. What an options desk needs to know is whether implied volatility is high or low relative to what will be realized, and that is the comparison made here.

The horizon is 21 trading days because it matches the VIX's 30-calendar-day window: the models and the VIX forecast the same quantity.

## 2. Data

Daily closes from Yahoo Finance, in one snapshot with values through 2026-07-23, kept unchanged (checksums are in the repository).

| Series | Starts | Role |
|---|---|---|
| S&P 500 index | 1990 | Realized volatility is computed from its daily log returns |
| VIX | 1990 | 30-day implied volatility: the market's forecast and the benchmark |
| VIX3M | 2006 | 3-month implied volatility: the slope of the term structure |
| VVIX | 2007 | Volatility of the VIX |

The sample is split by date, once, before any analysis:

| Set | Forecast dates | Used for |
|---|---|---|
| Training | 1990-01 to 2022-11-18 | Exploration, model design and tuning (notebooks 01–05) |
| Evaluation | 2022-11-21 to 2025-06-24 (648 forecasts) | The one comparison of every forecast (notebook 06) and the trading test (07) |
| Test | 2025-07-25 to 2026-06-23 (229 forecasts) | A final check, run once (notebook 08) |
| Later observations | 2026-07-24 to 2026-11-04 (73 forecasts) | Downloaded for the first time in notebook 08 and scored once |

## 3. What Is Forecast and How It Is Scored

**Target.** Realized volatility is the standard deviation of the last 21 daily log returns, annualized and in percent, so it is on the same scale as the VIX. The target on day *t* is the realized volatility of days *t*+1 to *t*+21. A forecast made on day *t* may use only information dated *t* or earlier.

**Overlapping targets.** Targets on neighboring days share 20 of their 21 returns. This has two consequences that shape the whole design. First, a training row whose 21-day window reaches past a cutoff date would leak the future, so the last 21 rows before every cutoff are dropped. Second, 648 daily forecasts are far fewer independent observations than they look: about 31 non-overlapping months. All statistical tests use standard errors that allow for the overlap.

**Benchmarks.** Three naive forecasts need no model: the random walk (next month equals last month), the long-run average, and the EWMA, an average of past squared returns whose weights fade by 6% a day (the RiskMetrics rule). The fourth benchmark is the VIX. On the training set the EWMA was the best naive forecast on every measure, so it was fixed in advance as the one the models must beat.

**Error measure.** The main measure is QLIKE, computed on variance (the square of volatility):

QLIKE = *v*/*q* − ln(*v*/*q*) − 1, with *v* the realized variance and *q* the forecast variance.

It is zero for a perfect forecast and lower is better. It was chosen for two reasons. It penalizes forecasts that are too low more than forecasts that are too high, which is the costly error for someone selling options. And realized volatility is only a noisy measurement of true volatility; QLIKE is one of the few measures whose ranking of forecasts survives that noise (Patton, 2011). RMSE, MAE and MAPE, the measures named in the brief, are reported in every table.

## 4. Rules Fixed in Advance

The comparison is a pre-registered study: the protocol (`reports/preregistration.md`) was frozen in the repository's first commit, before the comparison was run, and later changes are dated amendments, never edits. One earlier look is disclosed in the protocol: in August and September 2026, before it was written, two static forecasts (ARIMA and EGARCH, made from a single date) were scored over a period that covers the evaluation and test sets. No model was fit or tuned on those data.

**Design.** Each model's settings are fixed on the training set. In the evaluation set the model is refit every 21 trading days on all data available at that date and makes a forecast every day in between.

**Primary models.** Three models are tested formally: EGARCH, HAR-RV and gradient boosting. Each is tested against the EWMA and against the VIX, six tests in all, with the Holm correction for making six tests instead of one. Everything else is reported as description.

**Four verdicts.**

1. *Beats the naive benchmark:* QLIKE at least 10% below the EWMA's, and a Diebold–Mariano test (is the difference in average error more than chance?) with a corrected p-value below 0.05.
2. *Beats the VIX:* the same against the VIX. This is the question in the title.
3. *Adds information beyond the VIX:* in a regression of realized variance on the VIX's forecast and the model's forecast together, the model's coefficient is statistically significant.
4. *Economic value:* a trading rule built on the forecast does better than selling volatility every month.

**Abandon rule.** If no model meets verdict 1, the trading test runs on the EWMA instead of a model and the study's verdict is "reject".

**Power, stated in advance.** A calculation on the training set showed that with about 31 independent months only large gaps could be detected: about 30% of the benchmark's QLIKE between two naive forecasts and about 60% in comparisons with the VIX. The protocol therefore says that a result that is not significant is reported with its confidence interval and is not read as proof of no difference.

**Amendments.** Three dated amendments followed the freeze. On 2026-11-29, before any machine-learning model was fit, a second way of cross-validating (purged k-fold) was added as a robustness check. Two more were made on 2026-12-05, after model development and before the evaluation run. (1) Every model that is estimated at the 21-day horizon is trained by minimizing QLIKE, the measure it is scored on, instead of squared error; the earlier fits are kept in every table for comparison. (2) A planned follow-up on data from 2027 was replaced by a one-time check, in notebook 08, on the months after the data snapshot, which were never downloaded during the study. A dated note of 2026-12-06, written before notebook 08 was run, corrects the snapshot's dates: the files were created on 2026-07-25, not 2026-07-24, and their last values are dated 2026-07-23. It changes no rule and no result.

## 5. Exploratory Analysis (Notebook 01)

Three facts about the training set motivate the design.

- **Volatility is persistent and clusters.** Calm and turbulent periods come in runs, and the VIX's autocorrelation is still 0.56 at a lag of 63 trading days. Returns are close to unpredictable; their volatility is not. This is what makes forecasting volatility possible.
- **Implied volatility sits above realized volatility.** The VIX averages about 4 points above realized volatility on the same day and is above it on 88% of days. Option buyers pay a premium for protection, the *variance risk premium*, so the VIX is expected to be biased upward as a forecast.
- **Returns have fat tails and a longer left tail** (skewness −0.40, kurtosis 10.7). A seller of volatility collects a small premium most of the time and occasionally loses a great deal.

![VIX and realized volatility on the training set](figures/01_implied_vs_realized.png)

*The VIX and realized volatility, 1990–2022. Top: as observed on the same date. Bottom: the VIX against the volatility realized over the following 21 days, which is what it forecasts.*

## 6. Models

### 6.1 ARIMA (Notebook 03)

ARIMA models a series as a combination of its own past values and past forecast errors. It is fit to the logarithm of realized volatility, which is closer to symmetric.

- **Stationarity.** The ADF test rejects a unit root, which argues against differencing; the KPSS test, which has the opposite null hypothesis, rejects stationarity, which argues for it. Both results are common for a very persistent series. The series was differenced once, following the order-selection routine's KPSS-based choice.
- **Order selection.** The default stepwise search stopped at ARIMA(3,1,3) with nearly cancelling terms. An exhaustive search over about 120 candidates chose ARIMA(6,1,7) by AIC.
- **Diagnostics.** The residuals keep a little linear autocorrelation (Ljung–Box p = 0.034) and clear volatility clustering, which ARIMA does not model and which motivates the GARCH family.
- **Forecasts.** The forecast path flattens within about two to three weeks, so on its own ARIMA has little to say about a full month ahead.

### 6.2 GARCH Family (Notebook 04)

GARCH models the variance of daily returns directly: today's variance depends on yesterday's variance and yesterday's squared return. Three versions were fit by maximum likelihood.

- **GARCH(1,1):** persistence 0.986, so a shock to variance fades slowly (half-life about 49 days).
- **GJR-GARCH and EGARCH** let falls in the index raise variance more than rises of the same size (the leverage effect). Both find it, strongly.
- **Selection.** EGARCH has the lowest AIC of the three and was named the family's primary model before the evaluation. A 21-day forecast is made by simulating 1,000 return paths and computing the target on each.

### 6.3 Machine-Learning Models (Notebook 05)

These are trained directly on the target: features known on day *t*, the next 21 days' volatility as the label.

- **HAR-RV** (Corsi, 2009): a regression on volatility over the last day, week and month. The monthly window carries most of the weight.
- **Lasso-HAR:** the same with eight windows and a penalty that can drop the ones that do not help.
- **Gradient boosting:** many small decision trees added together, on 13 features including the VIX, the VIX3M − VIX slope and the VVIX. A second version without the option-market features measures how much they contribute.

Settings were chosen by cross-validation that only ever trains on earlier data and tests on later data, with the 21-row gap described above. Two further checks guard against fooling oneself: the choice of settings is nested inside each training fold (choosing them on the rows that are then scored made boosting look 16% better than it was), and the ranking was rechecked under a second way of cutting the data, purged k-fold.

On the training set, out of fold, the order by QLIKE was the VIX (0.421), HAR-RV (0.464), Lasso-HAR (0.497), boosting (0.526), then the EWMA (0.592). No model beat the VIX in development.

### 6.4 Two Further Forecasts

- **Calibrated VIX:** the VIX rescaled by a line fit on past data, to remove its upward bias.
- **Combinations** of HAR-RV, boosting, EGARCH and the VIX, with equal weights and with weights estimated on past forecasts.

## 7. Results on the Evaluation Set (Notebook 06)

Notebook 06 was run once, from committed code, and no code was changed after the results were seen.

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
| Gradient boosting without option-market features | secondary | 0.2806 | 7.17 | 4.85 | 36.1% |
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

*648 forecasts, 2022-11-21 to 2025-06-24, sorted by QLIKE. RMSE and MAE are in volatility points. "Comparison" rows are the fits the models had before the amendment of 2026-12-05.*

**The verdicts.**

| Primary model | QLIKE below the EWMA | p, corrected | QLIKE below the VIX | p, corrected | Weight beside the VIX (p) |
|---|---|---|---|---|---|
| EGARCH | 34.0% | 0.12 | 14.2% | 0.49 | 1.08 (0.23) |
| Gradient boosting | 28.1% | 0.33 | 6.6% | 0.98 | −0.25 (0.23) |
| HAR-RV | 22.7% | 0.34 | −0.4% | 0.98 | −0.07 (0.40) |

All three models clear the 10% threshold against the EWMA and none clears the test, so **no model meets verdict 1**. None meets verdict 2 or verdict 3. By the abandon rule the trading test runs on the EWMA, and the study's verdict is **reject**.

**Why large gaps are not significant.** EGARCH's 34% advantage over the EWMA has a p-value of 0.020 on its own and 0.12 after the correction for six tests. The 95% interval for the gap is wide (−0.23 to −0.02 in QLIKE units, against a benchmark level of 0.37). The reason is visible in the second figure below: until June 2024 every model was level with the EWMA or behind it, and the whole advantage was earned around the volatility spike of August 2024 and in the first half of 2025. A difference that rests on two episodes cannot be separated from chance with 31 independent months. This was the risk the power calculation had flagged.

![Forecasts against the target on the evaluation set](figures/06_forecasts_vs_target.png)

*Forecast (orange) against the realized volatility of the following 21 days (blue). Every forecast reacts after a spike has started; none anticipates one.*

![Cumulative QLIKE advantage over the EWMA](figures/06_cumulative_qlike_advantage.png)

*Running total of each forecast's QLIKE advantage over the EWMA. A rising line means the forecast is ahead.*

**No forecast is best on every measure.** GJR-GARCH has the lowest QLIKE, EGARCH the lowest RMSE and the calibrated VIX the lowest MAE. These three are the only forecasts in the top five on all four measures. GJR-GARCH was not one of the three models named in advance, so its result is a description: across all 22 comparisons reported, its p-value against the EWMA (0.006) would be about 0.13 after correction.

**The verdict against the EWMA depends on which GARCH model was named.** EGARCH and GJR-GARCH are 1.6% apart in QLIKE. Had GJR-GARCH been named in place of EGARCH, its corrected p-value would be about 0.035 and verdict 1 would be met; had all three GARCH models been named, about 0.058. EGARCH was chosen on training data (lowest AIC) before the evaluation, so the registered result stands, and the fair reading is that the GARCH family is at the border of significance against the EWMA. The answer on the VIX does not depend on the choice: neither model beats it (p = 0.135 and 0.163 before correction) or adds information beyond it.

**The VIX.** As quoted, the VIX is tenth of twenty on QLIKE and second to last on MAE, because it sits above realized volatility most of the time. Rescaled, it is in the top five on every measure. In the regressions behind verdict 3 the VIX keeps a significant weight beside almost every model, and the model's weight is slightly negative and not significant. In the other direction, adding the option-market features to a least-squares HAR-RV lowers its RMSE from 6.99 to 6.28, a significant improvement (Clark–West test, p = 0.008). Option prices improve a forecast built from past volatility; nothing built from past volatility is shown to improve on option prices.

**Training on the scoring measure made little difference here.** Each of the five models trained by QLIKE scored slightly better on QLIKE than its earlier fit (by 1% to 2% for HAR-RV, Lasso-HAR and boosting, 9% for the calibrated VIX and 21% for ARIMA), and none of the differences is statistically significant.

**When the models help.** In the calm period from November 2022 to the end of 2023 the EWMA beat all three primary models. EGARCH's lead comes from days when the VIX is above its one-year median; on calm days the calibrated VIX and boosting are best.

**Calibration.** EGARCH, the calibrated VIX and the estimated combination pass a test of unbiasedness (Mincer–Zarnowitz); the others overreact, forecasting high volatility after a spike has already happened. The 95% intervals simulated by the GARCH models contained the outcome about 90% of the time overall and only 64% to 78% of the time in the first half of 2025.

## 8. Trading Test (Notebook 07)

Under the abandon rule the registered trading rule ran on the EWMA forecast, not on a model, so this section says nothing for or against the models as trading signals.

**The rule.** Every 21 trading days (a "month" below; 31 positions in all) the rule takes one position in a one-month variance swap struck at the VIX. It sells variance when the VIX is high relative to the forecast (the gap between implied and forecast variance is above its median on the training set), buys when the forecast is above the VIX, and stays flat otherwise. A cost of 0.65 volatility points is charged on every position, half the median bid-ask spread of one-month variance swap rates reported by Van Tassel (2022). Profit and loss is in variance points (volatility points squared): selling at a VIX of 20 and realizing a volatility of 15 earns 400 − 225 = 175 before costs.

| Strategy | Positions | Total P&L | Sharpe ratio | Months with a gain | Worst month |
|---|---|---|---|---|---|
| Registered rule on the EWMA | 10 short, 7 long, 14 flat | −1,613 | −0.51 | 8 of 17 | −1,834 |
| Sell every month | 31 short | +807 | 0.25 | 25 of 31 | −1,834 |
| Sell when the VIX is above its one-year median | 12 short, 19 flat | −814 | −0.26 | 9 of 12 | −1,834 |

![The VIX, the EWMA forecast and the positions (top); cumulative profit and loss of the three strategies (bottom)](figures/07_trading_test.png)

**Verdict 4 is not met.** Month by month the rule earned 78 variance points less than selling every month, with a standard error of 27.

- **Where the rule lost.** All seven long positions lost money. The rule buys when the EWMA is above the VIX, which happens in the weeks after volatility has jumped: the EWMA is an average of the past and is still high, while volatility is already falling. In the 14 months it stayed flat, selling would have earned about 600.
- **What selling earns and what it risks.** Selling every month gained in 25 of 31 months, because the VIX is usually above the volatility that follows. That difference is the variance risk premium, the price buyers of options pay for protection. One month, entered on 2025-03-28, lost 1,834: more than twice the gain of the whole sample. The rule was short in that month too.
- **Costs decide the sign.** Selling every month earns 1,482 with no cost, 807 at the registered cost, 159 at twice that cost and loses 510 at a cost of 2.0 volatility points. The other two strategies lose at every cost, including zero.
- **How far to trust it.** With 31 months a Sharpe ratio is known only to within about ±1.2, so none of the three can be told apart from zero. By the reading fixed in advance, the gain from selling every month is payment for carrying risk, not forecasting skill.

## 9. Final Assessment (Notebook 08)

The frozen models were rolled once through two samples that no earlier analysis used. The verdicts were fixed on the evaluation set, so these results are for comparison, and they are reported whatever they show.

- **The test set:** 229 daily forecasts from 2025-07-25 to 2026-06-23, about 11 independent months, in a calm year.
- **The later observations:** 73 forecasts from 2026-07-24 to 2026-11-04, three to four independent months, in a turbulent stretch. Their outcomes were downloaded for the first time on the day of the run, so they are the only data in the study that had never been examined. The download changed no earlier value.

| Forecast | Evaluation set | Test set | Later observations | Test set and later |
|---|---|---|---|---|
| EGARCH | 0.243 (2) | 0.179 (7) | 0.476 (7) | 0.251 (7) |
| HAR-RV | 0.285 (11) | 0.187 (13) | 0.612 (12) | 0.289 (12) |
| Boosting | 0.265 (6) | 0.165 (5) | 0.464 (6) | 0.238 (4) |
| GJR-GARCH | 0.240 (1) | 0.164 (4) | 0.549 (10) | 0.257 (9) |
| Calibrated VIX | 0.261 (5) | 0.163 (3) | 0.403 (3) | 0.221 (3) |
| VIX | 0.284 (10) | 0.291 (18) | 0.363 (1) | 0.309 (16) |
| EWMA | 0.369 (17) | 0.236 (17) | 1.105 (18) | 0.446 (18) |

QLIKE, with the rank among the twenty forecasts in brackets. Levels cannot be compared across samples, because they depend on how turbulent the period was. Ranks can.

![The three primary models and the VIX against the target on the test set](figures/08_forecasts_vs_target_test.png)

**Against the EWMA the picture is the same in every sample.** The three models' QLIKE is 21% to 30% below the EWMA's on the test set, 45% to 58% below on the later observations and 35% to 47% below on both together. None of these differences is significant (p-values of 0.15 to 0.36).

**Against the VIX the answer depends on the period.**

- **Calm test set:** the three models are 36% to 43% below the raw VIX, and all three differences are significant after correction (p = 0.025, 0.004 and below 0.0001). On that sample alone the criterion of verdict 2 would be met.
- **Why:** the VIX's upward bias. It stayed above the volatility that followed almost all year (bottom panel above), so even forecasts with no skill beat it: the long-run average and the EWMA both have a lower QLIKE than the raw VIX. Rescaled for its bias, the VIX is third, ahead of all three models.
- **Turbulent later observations:** the raw VIX is the best of the twenty forecasts, and the models are 28% to 69% above it.
- **Both together:** no model differs significantly from the VIX (6% to 23% lower, p-values of 0.15 to 0.81).

**What held up.** Two forecasts are in the top six in all three samples: the calibrated VIX (5th, 3rd, 3rd) and boosting (6th, 5th, 6th), whose two most important inputs are the VIX and the slope of its term structure. The EWMA, the random walk and ARIMA by maximum likelihood are in the bottom four in all three. The winners of the evaluation set did not stay winners: GJR-GARCH went from 1st to 4th to 10th, and EGARCH from 2nd to 7th to 7th.

**The estimation amendment.** Fitting by QLIKE was the better choice in every sample for ARIMA, HAR-RV and Lasso-HAR, by a wide margin only for ARIMA. For boosting it was better in two samples and significantly worse on the test set, where the squared-error fit has the lowest QLIKE of all twenty forecasts (0.126 against 0.165, p = 0.007).

**Bias and trading on the test set.** No forecast passes the test of unbiasedness there: forecasts jump after a spike, and volatility then fell back. Beside the VIX every model's coefficient is significant and negative, so the models add no positive information to it. The trading rule on the EWMA earned 1,188 variance points in 11 months, against 1,591 for selling every month, which gained in 10 of the 11.

## 10. Conclusion

**Can time-series and machine-learning models beat the VIX? Not demonstrably, and the question is better split in two.**

- **As quoted, the VIX is a biased forecast.** It includes a premium, so it sits above the volatility that follows. In calm periods anything unbiased beats it, including forecasts with no skill. In turbulent periods it is the best forecast available. The models' record against it follows the period: at most 14% better on the evaluation set (not significant), significantly better on the calm test set, and worse on the turbulent months after it.
- **Rescaled for that bias, the VIX is as good as any model.** The calibrated VIX is the only forecast in the top five in every sample, and no model added measurable positive information to the VIX.
- **Against a free benchmark the models look better and are not proven better.** The three registered models had 21% to 58% lower error than the EWMA in every sample, and in none is the gap statistically significant. On the evaluation set the outcome turned on which of two nearly identical GARCH models had been named in advance.
- **A simple timing rule lost value.** Run on the EWMA, as the protocol required once no model had passed, the trading rule lost money where selling volatility every month earned a premium, and that premium can be wiped out by a single month.

**Verdict, by the rule fixed in advance: reject.** Do not deploy these models as an improvement on free forecasts on the strength of this evidence. What the evidence supports is narrower: option-market information, corrected for its bias, is the benchmark to beat, and about 30 independent months are too few to tell a 30% improvement from luck.

## 11. Limitations

- **Sample size.** About 31 independent months in the evaluation set. The design could detect only large differences, and the result depends heavily on two episodes.
- **One index, one horizon, daily data.** Realized volatility from daily closes is a noisy measurement; intraday data would give a better target and better features.
- **Timing.** The VIX closes at 4:15pm and the index at 4:00pm, so the VIX carries 15 minutes of the period it forecasts. The comparison uses the data as published and is not a 4:00pm trading signal.
- **The estimation amendment** was made after the training-set results with squared-error fits had been seen, though before the evaluation set was examined. The earlier fits are shown in every table for that reason.
- **The evaluation and test sets are not untouched.** Before the protocol existed, two static forecasts were scored over a period that included both. This is disclosed in the protocol, and the months after the snapshot are reported separately because they are the only data never examined.
- **The final samples are small.** About 11 independent months in the test set and three to four after it. The significant result against the VIX on the test set rests on one calm year.
- **The trading test is a proxy:** variance swaps struck at the VIX with an assumed cost, with no executable quotes, margin or hedging.
- **Choice of the GARCH model.** EGARCH was named by AIC, which measures one-day fit inside the training set. Choosing by 21-day out-of-fold QLIKE, as was done for the other models, would have matched the study's own yardstick. Verdict 1 is sensitive to this choice (Section 7).
- **Model scope.** Normal shocks in the GARCH models, no neural networks, no regime-switching or stochastic-volatility models, no data beyond prices and implied-volatility indices.

## 12. References

- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
- J.P. Morgan/Reuters (1996). *RiskMetrics — Technical Document*, Fourth Edition.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
- Van Tassel, P. (2022). Equity volatility term premia. Federal Reserve Bank of New York Staff Reports, No. 867.

The protocol, every design decision, every result and every model fit are recorded in `reports/preregistration.md`, `reports/decisions_log.md`, `reports/findings_log.md` and `reports/experiments.md`.
