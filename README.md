# Implied vs. Realized Volatility: Can Time-Series and ML Models Beat the VIX?

**Research question:** Can classical time-series models (ARIMA, GARCH) and machine-learning models (HAR-RV, gradient boosting) forecast S&P 500 realized volatility over the next 21 trading days more accurately than naive benchmarks (random walk, historical mean, EWMA) and the market's own forecast, the VIX? And if so, is the improvement large enough to trade profitably on the gap between implied and realized volatility, net of costs?

The last part of the study tests the trading question with the **variance risk premium**: implied volatility is persistently higher than the volatility that is realized afterwards, one of the best-documented patterns in options markets. If a model forecasts realized volatility better than implied volatility does, the gap between the two carries information that can be traded.

## Result in brief

- **Verdict: reject.** By the rules fixed in advance, the models are not shown to add forecasting value over a free benchmark. The benchmark is the EWMA, a simple rule that averages recent squared returns with fading weights. On the evaluation set (648 daily forecasts, 2022-11 to 2025-06) the three registered models (EGARCH, HAR-RV and gradient boosting) had a QLIKE 23% to 34% below the EWMA's. QLIKE is the project's main error measure; lower is better. To pass the first of four registered verdicts, a model's gap must be at least 10% and statistically significant. None of the gaps is significant after the planned correction for six tests: the sample holds about 31 independent months.
- **The VIX as quoted is biased, and rescaled it is as good as any model.** The models beat the raw VIX significantly over a calm test year and lost to it over the turbulent months that followed. The VIX rescaled for its upward bias by a line fit on past data is the only one of the twenty forecasts in the top five on QLIKE in every sample.
- **The trading test ran on the simple benchmark,** as the protocol required once no model had passed. Selling variance is a one-month bet that realized variance will come in below the variance implied by the VIX. After costs the test's timing rule lost money (a Sharpe ratio of -0.51) where selling variance every month earned a premium (a Sharpe ratio of 0.25). The rule also lost before costs. The Sharpe ratio is the mean monthly profit over its standard deviation, annualized. With 31 months neither ratio can be told apart from zero.
- **Forecasting the VIX itself,** a registered secondary analysis, follows the wording of the project brief, which asked for forecasts of implied volatility. One month ahead, ARIMA and a regression on the VIX's own history had about 11% lower RMSE (root mean squared error, in VIX points) than assuming no change, and gradient boosting about 11% higher. None of the differences in squared error is statistically significant.

The full writeup is in [`reports/report.md`](reports/report.md). The protocol and its dated amendments are in [`reports/preregistration.md`](reports/preregistration.md).

## Data

| Series | Source | Span | Role |
|---|---|---|---|
| S&P 500 (^GSPC) | Yahoo Finance | from 1990 | Realized volatility computed from daily log returns |
| VIX | Yahoo Finance | from 1990 | 30-day implied volatility, the market's forecast and a benchmark |
| VIX3M | Yahoo Finance | from 2006 | Term-structure slope feature |
| VVIX | Yahoo Finance | from 2007 | Vol-of-vol feature |

`python src/data.py` downloads the four series. The analysis uses a snapshot pulled on 2026-07-25, with values through 2026-07-23 (2026-07-17 for the VIX3M). The files are not in the repository. Their SHA-256 checksums are in `data/raw/SHA256SUMS`. On a fresh clone the script rebuilds that snapshot: it stops each series at the date of its last value in the snapshot and then compares each file with its checksum. A file that differs is not the file the analysis used, for example because Yahoo Finance has revised a value since the snapshot was pulled. The script reports it and leaves it in place. The script never overwrites an existing snapshot: on a machine that already has one, a new pull goes to `data/pulls/<date>/` and runs to the day it is made.

## How the study is set up

The project has two parts. **Part I is exploratory**: the data and the well-known patterns of returns and volatility, which motivate the design. **Part II is a pre-registered confirmatory study.** I froze the evaluation protocol before the comparison was run: the target, the benchmarks, the loss functions, the validation scheme, and the rules for success and for abandoning. Under that protocol I developed two classical baselines and two machine-learning models on the training set, compared them out of sample once, and then ran the registered trading test. No model had passed, so by the protocol's rule that test used the benchmark's forecast. The baselines' specifications (the ARIMA order and the GARCH variant) were chosen on training data before the protocol was written.

One split date governs everything. Notebooks 01 to 05 use data through 2022-11-18 only. Under the protocol, every forecast of realized volatility is scored once, in notebook 06, on the same window: forecast origins 2022-11-21 to 2025-06-24, chosen so that every evaluation label ends before the test set begins.

The final twelve months of the sample, the test set, are reserved. No analysis of Part II uses them until the frozen models are assessed on them once, in notebook 08. These later data, like the evaluation set, are not untouched: before the protocol existed, exploratory statistics were computed on the full sample and two static forecasts were scored over a period that included both. The protocol discloses this. Notebook 08 also scores the frozen models once on the months after the data snapshot, which were downloaded for the first time on the day of that run.

Notebook 09 is the registered secondary analysis of the VIX level. It was run once for its results, on the evaluation set, after the primary analysis was written up, and it is outside the verdicts.

## Notebooks

| Notebook | What it does |
|---|---|
| [`01_data_and_eda.ipynb`](notebooks/01_data_and_eda.ipynb) | Part I. Well-known patterns of returns and volatility on the training set: clustering, persistence, fat tails, implied against realized volatility |
| [`02_evaluation_design.ipynb`](notebooks/02_evaluation_design.ipynb) | Part II starts here. The forward-looking 21-day target, overlapping labels and purging, the naive benchmarks (random walk, expanding mean, EWMA), the loss functions (RMSE, MAE, QLIKE) and the pre-registered success criteria |
| [`03_stationarity_and_arima.ipynb`](notebooks/03_stationarity_and_arima.ipynb) | The ARIMA baseline: ADF tests, ACF and PACF, order selection, diagnostics |
| [`04_garch.ipynb`](notebooks/04_garch.ipynb) | The GARCH family: GARCH(1,1), GJR-GARCH (leverage effect), EGARCH |
| [`05_ml_models.ipynb`](notebooks/05_ml_models.ipynb) | HAR-RV as a direct 21-day forecast, regularized HAR, and gradient boosting with point-in-time features (VIX, term structure, VVIX). Each is estimated by QLIKE, the loss that scores it, with its squared-error fit kept for comparison. Also an implied-vol ablation, and purged k-fold and nested-tuning robustness checks |
| [`06_walk_forward_evaluation.ipynb`](notebooks/06_walk_forward_evaluation.ipynb) | Rolling-origin comparison of every model against the benchmarks and the VIX: Diebold-Mariano tests, Mincer-Zarnowitz and encompassing regressions, forecast combinations, regime breakdown |
| [`07_variance_risk_premium.ipynb`](notebooks/07_variance_risk_premium.ipynb) | The registered trading rule (signal, costs, Sharpe ratio, drawdown) against selling variance every month. It runs on the EWMA forecast, as the abandon rule requires when no model meets the first verdict |
| [`08_final_assessment.ipynb`](notebooks/08_final_assessment.ipynb) | The frozen models scored once on the test set and on the months after the data snapshot |
| [`09_vix_level_secondary.ipynb`](notebooks/09_vix_level_secondary.ipynb) | The registered forecasts of the VIX itself 21 trading days ahead (random walk, ARIMA, HAR on the VIX, gradient boosting), scored by RMSE and MAE on the evaluation set. The settings were carried over from notebooks 03 and 05 and fixed before the run |

The reasoning behind the main design choices is in `reports/decisions_log.md`. Results worth remembering are in `reports/findings_log.md`. Every model fit is logged in `reports/experiments.md`.

## Repository structure

```
notebooks/   numbered analysis notebooks (read in order)
src/         shared code: data download, evaluation helpers, features, models, the walk-forward pipeline, the trading rule, the secondary analysis, figure style
             split_counts.py: counts the splits of the boosting trees by feature (decisions log)
data/        raw series, downloaded with src/data.py (only the snapshot's checksums are in the repository)
reports/     the writeup, the pre-registration, the findings and decisions logs, the experiment ledger, figures
```

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/data.py
```
