# Implied vs. Realized Volatility: Can Time-Series and ML Models Beat the VIX?

**The question.** The VIX is the option market's forecast of how much the S&P 500 will move over the next 30 days. Can a statistical or machine-learning model make a better forecast than the VIX, or than a simple free rule? And if it can, is the difference large enough to trade for a profit after costs?

**What I did.** I compared ARIMA, GARCH models, HAR-RV and gradient boosting with simple benchmarks and with the VIX. They all forecast realized volatility, which is how much the index really moves, over the next 21 trading days. The study is pre-registered: I wrote down the benchmarks, the error measure, the tests and what counts as success before I ran the comparison.

## Result in brief

- **Verdict: reject.** On 648 walk-forward daily forecasts from November 2022 to June 2025 the three main models (EGARCH, HAR-RV and gradient boosting) had 23% to 34% lower error than the benchmark. The benchmark is the EWMA, an average of past squared returns in which recent days count more. The error measure is QLIKE, and lower is better. But the forecasts overlap, so the sample holds only about 31 separate months. After the planned Holm correction for six Diebold-Mariano tests none of the gaps is statistically significant. So by the rules fixed in advance the models are not shown to beat a free benchmark.
- **The VIX is too high on average, and rescaled it is near the top in every sample.** Rescaled by a line fit on past data, it is the only one of the twenty forecasts that stays in the top five on QLIKE. Against the raw VIX the models' result depends on the period: significantly better over a calm test year, and worse, but not significantly, over the turbulent months that followed.
- **The trading rule lost money.** No model had passed, so by the rules the test ran on the EWMA. The rule sells variance when the VIX is high against the forecast and buys it when the VIX is below the forecast. After costs its Sharpe ratio was -0.51, against 0.25 for selling variance every month. With 31 months neither can be told apart from zero.
- **Forecasting the VIX itself,** a secondary analysis: one month ahead, ARIMA and a regression on the VIX's own history had about 11% lower RMSE than assuming no change, and gradient boosting about 11% higher. None of the differences in squared error is statistically significant.

The full write-up is in [`reports/report.md`](reports/report.md). The rules are in [`reports/preregistration.md`](reports/preregistration.md). Later changes to them are at the end of that file, each with its date.

## How the study is set up

| Period | Forecast dates | Used for |
|---|---|---|
| Training | 1990 to 2022-11-18 | exploring the data, choosing the models and their settings |
| Evaluation | 2022-11-21 to 2025-06-24 | the comparison that decides, and the trading test |
| Test | 2025-07-25 to 2026-06-23 | one more look with the same frozen models |
| Later months | 2026-07-24 to 2026-11-04 | the same, on data downloaded for the first time on the day of the run |

The evaluation and test periods were not completely new. Before I wrote the rules, exploratory statistics were computed on the full sample and two forecasts, each made from a single date, were scored over these years. The protocol says so. Only the later months had never been looked at.

**Walk-forward.** In the evaluation period each model is refit every 21 trading days on all data up to that date, and it makes a forecast every day in between.

**What counts as success.** A model beats a benchmark if its QLIKE is at least 10% lower and the p-value is below 0.05 after the correction for six tests.

**How the models learn.** In the main comparison every model learns with the formula of QLIKE, the measure that scores the forecasts. What differs is the outcome they learn from. HAR-RV, Lasso-HAR, gradient boosting and ARIMA learn from the volatility of the next 21 days. The GARCH models describe daily returns, so they learn one day at a time, by maximum likelihood. With normal shocks that is the same formula with one day's squared shock (the return minus its average) in the place of the 21-day variance. Notebook 04, Part 3 shows why, with a small example.

## Notebooks

| Notebook | What it answers |
|---|---|
| [`01_data_and_eda.ipynb`](notebooks/01_data_and_eda.ipynb) | What do returns and volatility look like? Clustering, persistence, fat tails, the VIX against realized volatility |
| [`02_evaluation_design.ipynb`](notebooks/02_evaluation_design.ipynb) | How are forecasts judged? The 21-day target, the benchmarks, the loss functions, the tests and the success criteria |
| [`03_stationarity_and_arima.ipynb`](notebooks/03_stationarity_and_arima.ipynb) | ARIMA: tests for stationarity, choice of the order, diagnostics |
| [`04_garch.ipynb`](notebooks/04_garch.ipynb) | GARCH(1,1), GJR-GARCH and EGARCH, and whether a fall in the index raises volatility more than a rise |
| [`05_ml_models.ipynb`](notebooks/05_ml_models.ipynb) | HAR-RV, Lasso-HAR and gradient boosting on the training set, with purged k-fold and nested tuning as checks |
| [`06_walk_forward_evaluation.ipynb`](notebooks/06_walk_forward_evaluation.ipynb) | **The main result:** every model against the benchmarks and the VIX, with the Diebold-Mariano tests and the verdicts |
| [`07_variance_risk_premium.ipynb`](notebooks/07_variance_risk_premium.ipynb) | Does the trading rule beat selling variance every month? |
| [`08_final_assessment.ipynb`](notebooks/08_final_assessment.ipynb) | Does the picture hold on the test set and on the later months? |
| [`09_vix_level_secondary.ipynb`](notebooks/09_vix_level_secondary.ipynb) | Where will the VIX itself be one month from now? |

The reasons behind the design choices are in `reports/decisions_log.md`, the results in `reports/findings_log.md`, and every model fit in `reports/experiments.md`.

## Data

Daily closes from Yahoo Finance: the S&P 500 and the VIX from 1990, the VIX3M (3-month implied volatility) from 2006 and the VVIX (the volatility of the VIX) from 2007.

`python src/data.py` downloads them. The analysis uses one snapshot with values through 2026-07-23 (2026-07-17 for the VIX3M). The later months come from one more download, made in notebook 08 on 2026-12-06. The files are not in the repository, but the snapshot's checksums are, in `data/raw/SHA256SUMS`. On a fresh clone the script rebuilds the snapshot, compares each file with its checksum and reports any that differ, for example because Yahoo Finance has revised a value. It never overwrites an existing snapshot.

## Repository structure

```
notebooks/   the analysis, numbered in reading order
src/         shared code: data download, evaluation helpers, features, models, the walk-forward pipeline, the trading rule
data/        raw series, downloaded with src/data.py (only the checksums are in the repository)
reports/     the write-up, the rules, the logs and the figures
```

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/data.py
```
