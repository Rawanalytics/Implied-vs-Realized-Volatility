# Implied vs. Realized Volatility: Can Time-Series and ML Models Beat the VIX?

## Summary

The VIX is the option market's forecast of how much the S&P 500 will move over the next month. I ask whether statistical and machine-learning models can make a better forecast, or at least a better one than simple free rules. I wrote down and committed every rule of the comparison before I ran it: the target, the benchmarks, the error measure, the tests and what would count as success.

**On this evidence the answer is no.** On 648 daily forecasts (November 2022 to June 2025) the three main models had 23% to 34% lower error than the simple benchmark. The best of them, EGARCH, was 14% below the VIX. But the forecasts overlap, so the sample holds only about 31 separate months, and almost all of the advantage came from two turbulent episodes. After the correction for the six planned tests none of these gaps is statistically significant. By the rule fixed in advance the verdict is **reject**: the models are not shown to add forecasting value over a free benchmark.

Four more results:

- **The VIX is biased, and rescaled it is near the top in every sample.** It sits above the volatility that follows most of the time. Rescaled for that bias, it is the only one of the twenty forecasts that stays in the top five on QLIKE, the main error measure. No model added measurable positive information to the VIX.
- **The trading rule lost money.** It ran on the simple benchmark, as my rules required once no model had passed. Selling volatility every month earned a premium, but it gave most of it back in a single month.
- **Later data did not change the verdict.** Against the simple benchmark the models were again better and again not significantly so. Against the VIX the answer depended on the period: significantly better over a calm year, and worse, but not significantly, over the turbulent months after it.
- **Forecasting the VIX itself,** which is what the project brief literally asked for, gave no significant result either. ARIMA and a regression on the VIX's own history had about 11% lower RMSE than assuming no change, and gradient boosting had about 11% higher.

## 1. The Question

Can time-series models (ARIMA, GARCH) and machine-learning models (HAR-RV, gradient boosting) forecast the S&P 500's realized volatility over the next 21 trading days better than naive benchmarks, and better than the VIX? And if they can, is the improvement large enough to trade for a profit after costs?

**Realized volatility** is how much the index really moved. **Implied volatility** is what option prices say will happen, and the VIX measures it. The project brief asked for forecasts of implied volatility. My target is realized volatility. The VIX is itself a forecast of realized volatility, so forecasting the VIX would be forecasting a forecast. What an options desk needs to know is whether implied volatility is high or low relative to what will be realized. The brief's own question, where the VIX will be in a month, is a secondary analysis (Section 10).

I use 21 trading days because that is about the VIX's own window of 30 calendar days.

## 2. Data

I use daily closes from Yahoo Finance, in one snapshot with values through 2026-07-23 (2026-07-17 for the VIX3M). Its checksums are in the repository. The later observations come from one more download, made in notebook 08.

| Series | Starts | Role |
|---|---|---|
| S&P 500 index | 1990 | Realized volatility is computed from its daily log returns |
| VIX | 1990 | 30-day implied volatility: the market's forecast and the benchmark |
| VIX3M | 2006 | 3-month implied volatility: the slope of the term structure |
| VVIX | 2007 | Volatility of the VIX |

The sample is split by date:

| Set | Forecast dates | Used for |
|---|---|---|
| Training | 1990-01 to 2022-11-18 | Exploration, model design and tuning (notebooks 01-05) |
| Evaluation | 2022-11-21 to 2025-06-24 (648 forecasts) | The one comparison of every forecast (notebook 06), the trading test (07), the VIX forecasts (09) |
| Test | 2025-07-25 to 2026-06-23 (229 forecasts) | A final check, run once (notebook 08) |
| Later observations | 2026-07-24 to 2026-11-04 (73 forecasts) | Downloaded for the first time in notebook 08 and scored once |

## 3. What Is Forecast and How It Is Scored

**Target.** Realized volatility is the standard deviation of 21 daily log returns, annualized and in percent, so it is on the same scale as the VIX. One unit on that scale is a vol point. A forecast made on day *t* covers days *t*+1 to *t*+21 and may use only information dated *t* or earlier.

**Overlap.** Targets on neighboring days share 20 of their 21 returns. This has two consequences. First, a training row whose 21 days reach past a cutoff date would leak the future, so I drop the last 21 rows before every cutoff. Second, 648 daily forecasts amount to only about 31 separate months of evidence. So all my tests use standard errors that allow for the overlap. Even separate months are not fully independent, because volatility persists: on the training set the correlation from one such month to the next is 0.66.

**Benchmarks.** Three naive forecasts need no model: the random walk (next month equals last month), the long-run average, and the EWMA, an average of past squared returns in which each day back counts 6% less (the RiskMetrics rule). On the training set the EWMA was the best of the three, so I fixed it in advance as the one the models must beat. The fourth benchmark is the VIX.

**Error measure.** The main measure is QLIKE. With *v* the realized variance (volatility squared) and *q* the forecast variance,

QLIKE = *v*/*q* - ln(*v*/*q*) - 1.

It is zero for a perfect forecast, and lower is better. I chose it for two reasons.

1. **Noise.** True volatility cannot be observed, so every forecast is scored against a noisy measurement of it. As long as the measured variance is right on average, the forecast that would win on QLIKE against true volatility also wins, on average, against the noisy measurement (Patton, 2011). RMSE, MAE and MAPE do not have this property.
2. **The costly mistake.** QLIKE charges more for a forecast that is too low, and that is the expensive error for someone who sells options.

Notebook 02, Part 4 shows both with examples. RMSE, MAE and MAPE are reported beside QLIKE.

## 4. Rules Fixed in Advance

The comparison is pre-registered: the rules were written down before the results were known, so I could not choose them to fit the results. I froze them (the protocol, `reports/preregistration.md`) in the repository's first commit, before the comparison was run. Later changes are added at its end with a date.

**Walk-forward design.** I choose each model's settings on the training set. Then I move through the evaluation set in time order. Every 21 trading days the model is refit on all data available at that date, and it makes a forecast every day in between.

**Six tests.** I test three models formally: EGARCH, HAR-RV and gradient boosting, each against the EWMA and against the VIX. The Diebold-Mariano test asks whether the average difference in error is larger than chance. Six tests give six chances of a lucky result, so I correct the p-values with Holm's method: the smallest is multiplied by 6, the next by 5, and so on. Everything else is reported as description.

**Four verdicts.**

1. *Beats the naive benchmark:* QLIKE at least 10% below the EWMA's, with a corrected p-value below 0.05.
2. *Beats the VIX:* the same against the VIX. This is the question in the title.
3. *Adds information beyond the VIX:* in a regression of realized variance on the VIX's forecast and the model's forecast together, the model's coefficient is statistically significant.
4. *Economic value:* a trading rule built on the forecast does better than selling volatility every month.

If no model meets verdict 1, the trading test runs on the EWMA and the study's verdict is "reject".

**What the sample can show.** A calculation on the training set showed that even in one test, before any correction, about 31 separate months can confirm only large gaps: about 30% of the benchmark's QLIKE between two naive forecasts and 57% to 68% in comparisons with the VIX. So a result that is not significant is not read as proof of no difference.

**What had been seen before.** In August and early September 2026, before the protocol was written, the exploratory tests and plots were computed on the full sample, and two static forecasts (ARIMA and EGARCH, each made from a single date) were scored over a period that covers the evaluation and test sets. Two design choices followed from those results: adding the naive benchmarks and adding QLIKE. No model was fit or tuned on those data.

**What changed after the freeze.** I made three changes, all before the evaluation was run.

- On 2026-11-29 I added purged k-fold cross-validation as a robustness check (Section 6.3).
- On 2026-12-05, after the training results, I changed the loss the models learn with. Every model trained on the 21-day target now minimizes QLIKE, the measure that scores it. The standard fits they had before stay in the tables for comparison.
- On the same day I replaced a check planned for 2027 by a one-time check on the months after the data snapshot (Section 9), because the project is finalized in December 2026.

Two notes of 2026-12-06 correct the snapshot's dates and fix the settings of the VIX forecasts (Section 10).

## 5. Exploratory Analysis (Notebook 01)

Three facts about the training set motivate the design.

- **Volatility is persistent and clusters.** Calm and turbulent periods come in runs, and the VIX's autocorrelation is still 0.56 at a lag of 63 trading days. This persistence is what makes forecasting volatility possible.
- **The VIX sits above what follows.** It averages about 4 points above the volatility realized over the following 21 days and is above it on 85% of days. Measured on the same day the gap is the same size, so it is not a timing effect. Option buyers pay extra for protection. This is the *variance risk premium*, and it makes the VIX biased upward as a forecast.
- **Returns have fat tails and a longer left tail** (skewness -0.40, excess kurtosis 10.7). A seller of volatility collects a small premium most of the time and occasionally loses a great deal.

![VIX and realized volatility on the training set](figures/01_implied_vs_realized.png)

*The VIX and realized volatility, 1990-2022. Top: as observed on the same date. Bottom: the VIX against the volatility realized over the following 21 days, roughly the period it forecasts.*

## 6. Models

| Model | In one line | How it learns |
|---|---|---|
| ARIMA | forecasts volatility from its own past values and past errors | QLIKE of the 21-day forecast, starting from the maximum-likelihood fit |
| GARCH(1,1), GJR-GARCH, EGARCH | model the variance of daily returns | maximum likelihood on daily returns, which is QLIKE's formula for one day |
| HAR-RV | a regression on volatility over the last day, week and month | QLIKE of the 21-day forecast |
| Lasso-HAR | the same with eight windows and a penalty | QLIKE of the 21-day forecast, plus the penalty |
| Gradient boosting | many small decision trees added together | QLIKE of the 21-day forecast |

All of them learn with the same formula, the one that scores them. What differs is the outcome they learn from. The GARCH models describe daily returns, so they learn one day at a time. With normal shocks their maximum likelihood is QLIKE's formula with one day's squared shock (the return minus its average) in the place of the 21-day variance (notebook 04, Part 3). So I left their fit unchanged when I changed the others to QLIKE. Their equation says how the variance moves from one day to the next, and daily returns show that directly.

The table is for the forecasts of realized volatility. The models of Section 10 are scored by RMSE and MAE, and they learn by squared error and maximum likelihood.

### 6.1 ARIMA (Notebook 03)

I fit ARIMA to the logarithm of realized volatility, which is closer to symmetric.

- **Differencing.** Two tests disagree, which is common for a very persistent series. The ADF test rejects a unit root (a series with a unit root has no mean to return to). The KPSS test rejects stationarity (statistic 1.80 against a 5% critical value of 0.46). The order search uses the KPSS test, and I followed it: the model describes the daily change of the series.
- **Order.** The quick search stopped at (3,1,3), a model whose two kinds of terms nearly mirror each other, a sign that they may cancel. A full search over about 120 candidates chose (6,1,7) by AIC, a score that weighs the fit against the number of parameters.
- **What it misses.** The residuals keep a little autocorrelation (Ljung-Box p = 0.034) and clear volatility clustering, which ARIMA does not model because its shocks have one constant variance. Also, its forecast goes flat within about two to three weeks, so it has little to say about a full month ahead.

### 6.2 GARCH Family (Notebook 04)

The GARCH family starts from the daily returns and gives every day its own variance. In GARCH(1,1) today's variance is a constant, plus a weight times yesterday's squared shock (the return less its mean), plus a weight times yesterday's variance.

- **GARCH(1,1):** the two weights add up to 0.986, so a shock to variance fades slowly (half-life about 49 days).
- **GJR-GARCH and EGARCH** let falls in the index raise variance more than rises of the same size (the leverage effect). Both find it, strongly.
- **Selection.** EGARCH has the lowest AIC of the three, so I named it for the formal tests before the evaluation. Its 21-day forecast comes from 1,000 simulated return paths.

### 6.3 Machine-Learning Models (Notebook 05)

These models are trained directly on the target: the features are known on day *t*, and the label is the volatility of the next 21 days.

- **HAR-RV** (Corsi, 2009): the monthly window carries most of the weight.
- **Lasso-HAR:** the penalty can drop the windows that do not help.
- **Gradient boosting:** 13 features. Four of them come from option prices: the VIX, the VIX minus realized volatility, the slope VIX3M - VIX, and the VVIX. A second version without these four measures how much they contribute.

The VIX minus realized volatility is a column of its own because a tree splits on one column at a time. The refits behind the boosting forecasts of Sections 7 and 9 never split on it, and the boosting model of Section 10 does in every refit. All the counts are in the decisions log ("`vix - rv` stays in the boosting models").

**How the settings were chosen.** Each fold trains on earlier data and is scored on later data, with the 21-row gap described above. Two checks guard against fooling myself.

- *Nested tuning.* The settings are chosen again inside each training fold. Choosing them on the rows that are then scored made boosting look up to 16% better than it was.
- *Purged k-fold.* This checks whether the ranking depends on how the data are cut. With folds that only look forward, the early models have little history to train on: the first has 1,354 rows for HAR-RV and 644 for boosting. Here the data are cut into five blocks, and each block is scored by a model trained on the other four, before and after it. The training rows near the block's edges are removed, to keep the block's returns out of the training labels and features (the purge and the embargo). These models also train on later data, so this is only a check, and it chooses nothing. Under it boosting and HAR-RV were level, while HAR-RV was ahead in the forward-only folds. But here boosting kept settings chosen on the whole training set, which flatters its score. So I do not read this as boosting catching up.

**Results on the training set.** Every row is forecast by a model that did not train on it. The VIX had the lowest QLIKE (0.421), ahead of HAR-RV (0.464), Lasso-HAR (0.497), boosting (0.526) and the EWMA (0.592). So none of them beat the VIX in development.

### 6.4 Two Further Forecasts

- **Calibrated VIX:** the VIX rescaled by a line fit on past data, to remove its upward bias.
- **Combinations** of HAR-RV, boosting, EGARCH and the VIX, with equal weights and with weights estimated on past forecasts.

Both the line and the estimated weights are fit with QLIKE.

## 7. Results on the Evaluation Set (Notebook 06)

I ran notebook 06 once for the results, from committed code. Two later runs changed the titles of one figure and removed one redundant column from a secondary regression. After each of them every printed number was identical (decisions log, 2026-12-09 and 2026-12-23).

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

*648 forecasts, sorted by QLIKE. Lower is better for all four measures. RMSE and MAE are in vol points. "Comparison" rows are the standard fits the models had before I changed the training loss (Section 4). GJR-GARCH and GARCH(1,1) are not named in the protocol; I added them as descriptive rows before the run.*

**The verdicts.**

| Primary model | QLIKE below the EWMA | p, corrected | QLIKE below the VIX | p, corrected | Weight beside the VIX (p) |
|---|---|---|---|---|---|
| EGARCH | 34.0% | 0.12 | 14.2% | 0.49 | 1.08 (0.23) |
| Gradient boosting | 28.1% | 0.33 | 6.6% | 0.98 | -0.25 (0.23) |
| HAR-RV | 22.7% | 0.34 | -0.4% | 0.98 | -0.07 (0.40) |

*"p, corrected" is the p-value after the Holm correction for the six tests. The last column is the model's weight in the regression of verdict 3, with its p-value in brackets. Either sign would count if it were significant. A negative weight means that where the model differs from the VIX, it tends to point the wrong way.*

All three models clear the 10% threshold against the EWMA and none passes the test, so **no model meets verdict 1**. None meets verdict 2 or verdict 3. So the study's verdict is **reject**, and the trading test runs on the EWMA.

**Why is a gap of 34% not significant?** EGARCH's advantage over the EWMA has a p-value of 0.020 on its own and 0.12 after the correction for six tests. Its 95% interval, before the correction, is wide: -0.23 to -0.02 in QLIKE units, against a benchmark level of 0.37. The second figure below shows the reason. Until June 2024 all three were level with the EWMA or behind it. The whole advantage was earned around the volatility spike of August 2024 and in the first half of 2025. A gap that rests on two episodes in about 31 separate months is weak evidence.

![Forecasts against the target on the evaluation set](figures/06_forecasts_vs_target.png)

*Forecast (orange) against the realized volatility of the following 21 days (blue). Every forecast reacts after a spike has started; none anticipates one.*

![Cumulative QLIKE advantage over the EWMA](figures/06_cumulative_qlike_advantage.png)

*Running total of each forecast's QLIKE advantage over the EWMA. A rising line means the forecast is ahead.*

**The verdict against the EWMA depends on which GARCH model was named.** GJR-GARCH has the lowest QLIKE of all, 1.6% below EGARCH's. If I had named it in place of EGARCH, its corrected p-value would be about 0.035 and verdict 1 would be met. If I had named all three GARCH models, it would be about 0.058. Notebook 06 makes 22 comparisons against the EWMA and the VIX, the six registered ones and 16 more. Counted with all 22, it would be about 0.13. I named EGARCH on training data before the evaluation, so the registered result stands. The answer on the VIX does not depend on this choice: neither model beats it (p = 0.135 and 0.163 before correction) or adds information beyond it.

**The VIX.** As quoted, the VIX is tenth of twenty on QLIKE and second to last on MAE, because it sits above realized volatility most of the time. Rescaled, it is in the top five on every measure. The regressions of verdict 3 ask whether a forecast adds something to the VIX. Beside 14 of the 17 forecasts the VIX keeps a weight that is significant before correction, and there the other forecast's weight is negative and not significant. The exceptions are EGARCH, GJR-GARCH and the estimated combination. Beside eleven of the thirteen forecasts that use no option prices, the VIX's weight stays significant after a Holm correction across the 17 regressions. Beside the four that use option prices it does not. So option prices add information to most forecasts built from past volatility, and no single model built from past volatility is shown to improve on option prices.

**Two secondary results did not survive the correction.**

- *Option-market features in HAR-RV.* Adding the VIX, the slope and the VVIX to a least-squares HAR-RV lowers its RMSE from 6.99 to 6.28 (both trained on the rows since 2007, where these features exist). The Clark-West test, made for comparing a model with a larger one that contains it, gives p = 0.008. Counted with the 22 comparisons it would be about 0.18, and as a seventh test beside the six primary ones about 0.06.
- *A combination of EGARCH and the VIX,* about half each, had a QLIKE 10.7% below the VIX's (p = 0.012, about 0.26 corrected for the 22 comparisons). I would test this on new data before I call it a finding.

**Training with QLIKE helped a little, and not significantly.** Each of the five forecasts that have both fits scored better on QLIKE when trained with it: by 1% to 2% for HAR-RV, Lasso-HAR and boosting, 9% for the calibrated VIX and 21% for ARIMA. None of the differences is statistically significant. For most of the five the two fits differ in more than the loss (notebook 06, Part 4), so this is not a clean test of the loss alone.

**When the models help.** In the calm period from November 2022 to the end of 2023 the EWMA beat all three primary models. EGARCH's first place among them comes from days when the VIX is above its one-year median.

**Calibration.** HAR-RV, Lasso-HAR, boosting, GARCH(1,1) and ARIMA overreact: they forecast high volatility after a spike has already happened. A test of unbiasedness (Mincer-Zarnowitz) rejects 17 of the 20 forecasts before correction and 12 after a Holm correction across the 20. EGARCH, the calibrated VIX and the estimated combination pass, and the raw VIX is rejected only before correction (p = 0.045, about 0.18 after). The 95% intervals simulated by the GARCH models contained the outcome about 90% of the time overall and only 64% to 78% of the time in the first half of 2025.

## 8. Trading Test (Notebook 07)

No model had passed, so the registered rule ran on the EWMA forecast. This section says nothing for or against the models as trading signals.

**The trade.** A variance swap is a contract on how much the index moves over a fixed period. The seller receives a price agreed at the start and pays the variance that is realized. I use the VIX as that price. Profit is in variance points (vol points squared): selling at a VIX of 20 and realizing a volatility of 15 earns 400 - 225 = 175 before costs.

**The rule.** Every 21 trading days (a "month" below; 31 months in all) it takes at most one position:

- it **sells** when the VIX is high relative to the forecast (the gap between implied and forecast variance is above its median on the training set),
- it **buys** when the forecast is above the VIX,
- it stays **flat** otherwise.

The threshold for selling is not zero, because the gap is positive on most days and the rule would sell almost every month. Every position costs 0.65 vol points, half the median bid-ask spread of one-month variance swap rates in Van Tassel (2022). Those rates are built from option quotes and are not dealer quotes for actual swaps.

| Strategy | Positions | Total P&L | Sharpe ratio | Months with a gain | Worst month |
|---|---|---|---|---|---|
| Registered rule on the EWMA | 10 short, 7 long, 14 flat | -1,613 | -0.51 | 8 of 17 | -1,834 |
| Sell every month | 31 short | +807 | 0.25 | 25 of 31 | -1,834 |
| Sell when the VIX is above its one-year median | 12 short, 19 flat | -814 | -0.26 | 9 of 12 | -1,834 |

![The VIX, the EWMA forecast and the positions (top); cumulative profit and loss of the three strategies (bottom)](figures/07_trading_test.png)

*Top: the VIX, the EWMA forecast and the positions the rule took. Bottom: cumulative profit and loss of the three strategies, in variance points.*

**Verdict 4 is not met.** Month by month the rule earned 78 variance points less than selling every month, with a standard error of 27.

- **Why the rule did worse than selling every month.** In the 10 months in which the rule sold too, both earned the same, and that includes the worst month (next point). The gap comes from the other 21 months. All seven long positions lost money. The rule buys when the EWMA is above the VIX, which happens in the weeks after volatility has jumped. The EWMA is still high then, while volatility is already falling. Also, in the 14 months it stayed flat, selling would have earned about 600.
- **What selling earns and what it risks.** Selling every month gained in 25 of 31 months. But one month, entered on 2025-03-28, lost 1,834, which is more than twice the gain of the whole sample.
- **Costs decide the sign.** Selling every month earns 1,482 with no cost, 807 at the registered cost, 159 at twice that cost and loses 510 at a cost of 2.0 vol points. The other two strategies lose at every cost, including zero.
- **How far to trust it.** With 31 months a Sharpe ratio is known only to within about 1.2 either way, so I cannot tell any of the three apart from zero. By the reading fixed in advance, the gain from selling every month is payment for carrying risk, not forecasting skill.

## 9. Final Assessment (Notebook 08)

I rolled the frozen models once through two samples that no earlier notebook used. The verdicts were fixed on the evaluation set, so these results decide nothing, and I report them whatever they show.

- **The test set:** 229 daily forecasts from 2025-07-25 to 2026-06-23, about 11 separate months, in a calm year. Early drafts had looked at these dates (Section 4).
- **The later observations:** 73 forecasts from 2026-07-24 to 2026-11-04, three to four separate months, in a turbulent stretch. Their outcomes were downloaded for the first time on the day of the run, so they are the only data in the study that had never been examined.

| Forecast | Evaluation set | Test set | Later observations | Test set and later |
|---|---|---|---|---|
| EGARCH | 0.2434 (2) | 0.1794 (7) | 0.4759 (7) | 0.2511 (7) |
| HAR-RV | 0.2848 (11) | 0.1866 (13) | 0.6115 (12) | 0.2893 (12) |
| Boosting | 0.2650 (6) | 0.1654 (5) | 0.4639 (6) | 0.2376 (4) |
| GJR-GARCH | 0.2396 (1) | 0.1643 (4) | 0.5486 (10) | 0.2572 (9) |
| Calibrated VIX | 0.2609 (5) | 0.1625 (3) | 0.4033 (3) | 0.2207 (3) |
| VIX | 0.2837 (10) | 0.2912 (18) | 0.3629 (1) | 0.3085 (16) |
| EWMA | 0.3686 (17) | 0.2358 (17) | 1.1053 (18) | 0.4460 (18) |

*QLIKE, with the rank among the twenty forecasts in brackets. Levels cannot be compared across samples, because they depend on how turbulent the period was. Ranks can.*

![The three primary models and the VIX against the target on the test set](figures/08_forecasts_vs_target_test.png)

*Forecast (orange) against the realized volatility of the following 21 days (blue) on the test set. The bottom panel is the VIX.*

**Against the EWMA the picture is the same in every sample.** The three models' QLIKE is 21% to 30% below the EWMA's on the test set, 45% to 58% below on the later observations and 35% to 47% below on both together. None of these differences is significant, even before correction (p-values of 0.15 to 0.36).

**Against the VIX the answer depends on the period.**

- **Calm test set:** the three models are 36% to 43% below the raw VIX, and all three differences are significant after correction (p = 0.025, 0.004 and below 0.0001). On that sample alone verdict 2 would be met. The reason is the VIX's bias. It stayed above the volatility that followed almost all year, so even the long-run average and the EWMA beat it. Rescaled, the VIX is third, ahead of all three models.
- **Turbulent later observations:** the raw VIX is the best of the twenty forecasts, and the three models are 28% to 69% above it. The gap is not significant (p-values of 0.38 to 0.56 before correction).
- **Both together:** none of the three models differs significantly from the VIX (6% to 23% lower, p-values of 0.15 to 0.81 before correction).

**What held up.** Two forecasts are in the top six in all three samples: the calibrated VIX (5th, 3rd, 3rd) and boosting (6th, 5th, 6th). The EWMA, the random walk and ARIMA by maximum likelihood are in the bottom four in all three. GJR-GARCH went from 1st to 4th to 10th, and EGARCH from 2nd to 7th to 7th.

**Training with QLIKE** was the better choice in every sample for ARIMA, HAR-RV and Lasso-HAR, by a wide margin only for ARIMA. For boosting it was better in two samples and significantly worse on the test set: there the squared-error fit has the lowest QLIKE of all twenty forecasts (0.126 against 0.165; p = 0.0065, about 0.03 corrected for the five forecasts that have both fits).

**Bias and trading on the test set.** No forecast passes the test of unbiasedness there. Beside the VIX every model's coefficient is significant and negative, so the models add no positive information to it. The trading rule on the EWMA earned 1,188 variance points in 11 months, against 1,591 for selling every month, which gained in 10 of the 11.

## 10. Secondary Analysis: Forecasting the VIX (Notebook 09)

The brief asked for forecasts of implied volatility. So here I forecast the VIX itself 21 trading days ahead, with a random walk (the VIX stays where it is), ARIMA, a HAR-style regression on the VIX and gradient boosting. The protocol named the models and the scoring, RMSE and MAE on the evaluation set. I fixed the settings later, after the primary results were known, by carrying over the rules of notebooks 03 and 05. Every choice was then made on the training set. I ran the notebook once for the results and a second time to correct a figure label, with identical numbers (decisions log, 2026-12-09).

| Forecast | RMSE | MAE | MAPE | RMSE against the random walk |
|---|---|---|---|---|
| ARIMA(5,1,10) on the log of the VIX | 4.36 | 2.99 | 16.4% | 11.5% lower |
| HAR on the VIX | 4.39 | 3.01 | 16.9% | 10.9% lower |
| Random walk | 4.93 | 3.22 | 17.6% | |
| Gradient boosting | 5.46 | 3.57 | 20.2% | 10.8% higher |

*648 forecasts, 2022-11-21 to 2025-06-24. RMSE and MAE are in VIX points.*

![Each forecast against the VIX 21 trading days later, on the evaluation set](figures/09_vix_level_forecasts.png)

*Each forecast (orange) against the VIX 21 trading days later (red).*

- **The two models built on the VIX's own history did better than "no change", and boosting did worse.** None of the differences in squared error is statistically significant: the p-values against the random walk are 0.23 for ARIMA, 0.11 for HAR and 0.33 for boosting, uncorrected. The protocol registers no test for this analysis. I added it before the run as a description.
- **Where the difference shows.** After the spikes of August 2024 and April 2025 the random walk carries the spiked level forward, while the VIX a month later had fallen back. ARIMA and HAR forecast part of that fall. No forecast anticipated either spike.
- **How far to trust it.** The chosen ARIMA order is at the edge of the search (10 MA terms, the largest allowed), and 12 of its 31 refits reported a convergence warning. The result changes no verdict.

## 11. Conclusion

**I could not show that the models beat the VIX, or a free benchmark.**

- **As quoted, the VIX is a biased forecast.** It includes a premium, so it sits above the volatility that follows most of the time. The three main models' record against it follows the period: at most 14% better on the evaluation set (not significant), significantly better on the calm test set, and worse, but not significantly, on the turbulent months after it.
- **Rescaled for that bias, the VIX is near the top in every sample.** It is the only forecast that stays in the top five on QLIKE, and no model added measurable positive information to the VIX.
- **The models look better than the EWMA, but I could not prove it.** The three main models had 21% to 58% lower error in every sample, and in none is the gap statistically significant after the planned correction.
- **A simple timing rule lost value.** It ran on the EWMA. On the evaluation set it lost money, while selling volatility every month made some. That gain is fragile too: one month took back more than two thirds of what the other thirty had earned.

**Verdict, by the rule fixed in advance: reject.** On this evidence I would not use these models in place of free forecasts. Option-market information, corrected for its bias, is the benchmark to beat. Also, with six tests to correct for, a sample of this size is too small to tell a 30% improvement from luck.

## 12. Limitations

- **Sample size.** About 31 separate months in the evaluation set, and they are not fully independent (Section 3). The design could detect only large differences, and the result depends heavily on two episodes.
- **One index, one horizon, daily data.** Realized volatility from daily closes is a noisy measurement. Intraday data would give a better target and better features.
- **Timing.** The VIX closes at 4:15pm and the index at 4:00pm, so the VIX has seen 15 minutes of the period it forecasts.
- **The evaluation and test sets are not untouched** (Section 4). Only the months after the snapshot had never been examined.
- **The training loss was changed** after I had seen the training-set results, though before the evaluation. Both fits are in the tables, so the difference shows what the change did.
- **The final samples are small.** About 11 separate months in the test set and three to four after it. The significant result against the VIX rests on one calm year.
- **The secondary tests have no registered correction.** For each corrected p-value I say which tests I counted together. That choice is mine, made after the results. The Clark-West p-value is also an approximation (Clark and West, 2007), and it measures squared error and not QLIKE. Its standard error allows for 21 days of overlap. I repeated the six primary tests with 42 days, but not this one.
- **The trading test is a proxy:** variance swaps struck at the VIX with an assumed cost, with no executable quotes, margin or hedging.
- **Choice of the GARCH model.** I named EGARCH by AIC, which measures the one-day fit inside the training set. Choosing by 21-day QLIKE, as I did for the machine-learning models, would have matched the study's own yardstick. Verdict 1 is sensitive to this choice (Section 7).
- **Model scope.** Normal shocks in the GARCH models, no neural networks, no regime-switching or stochastic-volatility models, no data beyond prices and implied-volatility indices.
- **The settings of the VIX forecasts were fixed late,** after the primary results were known (Section 10).

## 13. References

- Clark, T. E., and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291-311.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174-196.
- J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document*, Fourth Edition.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246-256.
- Van Tassel, P. (2022). Equity volatility term premia. Federal Reserve Bank of New York Staff Reports, No. 867.

The protocol and my logs are in `reports/preregistration.md`, `reports/decisions_log.md`, `reports/findings_log.md` and `reports/experiments.md`.
