# Implied vs. Realized Volatility: Can Time-Series and ML Models Beat the VIX?

**Research question:** Can classical time-series models (ARIMA, GARCH) and machine-learning models (HAR-RV, gradient boosting) forecast S&P 500 realized volatility over the next 21 trading days more accurately than naive benchmarks (random walk, historical mean, EWMA) and the market's own forecast, the VIX — and if so, is the improvement large enough to trade profitably on the gap between implied and realized volatility, net of costs?

The final section tests this via the **variance risk premium**: implied volatility persistently
exceeds subsequently realized volatility, one of the best-documented regularities in options
markets. If a model forecasts realized volatility better than implied vol does, the spread
between them carries tradable information.

## Result in brief

- **Verdict: reject.** By the rules fixed in advance, the models are not shown to add forecasting value over a free benchmark. On the evaluation set (648 daily forecasts, 2022-11 to 2025-06) the three registered models had a QLIKE 23% to 34% below the EWMA's, and none of the gaps is statistically significant after the planned correction for six tests: the sample holds about 31 independent months.
- **The VIX as quoted is biased, and rescaled it is as good as any model.** The models beat the raw VIX significantly over a calm test year and lost to it over the turbulent months that followed. The VIX rescaled for its upward bias is the only forecast in the top five in every sample.
- **The trading test ran on the simple benchmark,** as the protocol required once no model had passed. Its timing rule lost money where selling variance every month earned a premium.
- **Forecasting the VIX itself,** a registered secondary analysis that follows the brief's wording: one month ahead, ARIMA and a regression on the VIX's own history had about 11% lower RMSE than assuming no change, and gradient boosting about 11% higher. None of the differences in squared error is statistically significant.

The full writeup is in [`reports/report.md`](reports/report.md); the protocol and its dated amendments are in [`reports/preregistration.md`](reports/preregistration.md).

## Data

| Series | Source | Span | Role |
|---|---|---|---|
| S&P 500 (^GSPC) | Yahoo Finance | 1990– | Realized volatility computed from daily log returns |
| VIX | Yahoo Finance | 1990– | 30-day implied vol — the market's forecast & our benchmark |
| VIX3M | Yahoo Finance | 2006– | Term-structure slope feature |
| VVIX | Yahoo Finance | 2007– | Vol-of-vol feature |

Reproduce the dataset with `python src/data.py`; the script never overwrites an existing snapshot (on a machine that already has one, a new pull goes to `data/pulls/<date>/`). The analysis uses a snapshot pulled on 2026-07-25, with values through 2026-07-23; the files are not in the repository, and their SHA-256 checksums are in `data/raw/SHA256SUMS`.

## Project roadmap

The project has two parts. **Part I is exploratory**: the data and the stylized facts of volatility, whose job is to motivate the design. **Part II is a pre-registered confirmatory study**: the evaluation protocol is fixed first (target, benchmarks, loss functions, validation scheme, success and abandon criteria); then two classical baselines and two machine-learning models are developed on the training set under it, compared out of sample once, and tested for economic value against the VIX. Modules 1–5 use the training set only; the evaluation set is examined for the first time in Module 6, and the final year of the sample only once, in Module 8.

**Part I — Exploratory**
- [x] **0. Setup** — environment, data acquisition, the train / evaluation / reserved split fixed before any analysis
- [x] **1. EDA** — stylized facts of volatility on the training set: clustering, persistence, fat tails, IV vs RV

**Part II — Pre-registered confirmatory study**
- [x] **2. Evaluation design** — forward-looking 21-day target, overlapping labels & purging, naive benchmarks (random walk, expanding mean, EWMA), loss functions (RMSE/MAE/QLIKE), pre-registered success criteria
- [x] **3. Stationarity & ARIMA baseline** — ADF tests, ACF/PACF, order selection, diagnostics
- [x] **4. GARCH family** — GARCH(1,1), GJR-GARCH (leverage effect), EGARCH
- [x] **5. ML models** — HAR-RV as a direct 21-day forecast, regularized HAR, gradient boosting with point-in-time features (VIX, term structure, VVIX), each estimated by QLIKE, the loss that scores it, with its squared-error fit kept for comparison; an implied-vol ablation, and purged k-fold and nested-tuning robustness checks
- [x] **6. Walk-forward evaluation** — rolling-origin comparison of every model against the benchmarks and the VIX: Diebold–Mariano tests, Mincer–Zarnowitz / encompassing regressions, forecast combinations, regime breakdown
- [x] **7. Variance risk premium signal** — the registered trading rule (signal, costs, Sharpe ratio, drawdown) against selling variance every month; run on the EWMA forecast, as the abandon rule requires when no model meets the first verdict
- [x] **8. Final assessment and writeup** — the frozen models scored once on the test set and on the months after the data snapshot (notebook 08); full research report ending in a deploy-or-reject verdict (`reports/report.md`)
- [x] **9. Secondary analysis: the VIX level** — the registered forecasts of the VIX itself 21 trading days ahead (random walk, ARIMA, HAR on the VIX, gradient boosting), scored by RMSE and MAE on the evaluation set; settings carried over from Modules 3 and 5 and fixed before the single run

One split date governs everything: Modules 1–5 use data through 2022-11-18 only, and every forecast of realized volatility is scored once, in Module 6, on the same window — forecast origins 2022-11-21 to 2025-06-24, chosen so that every evaluation label ends before the test set begins. The final twelve months of the sample are reserved: no Part II analysis uses them until the frozen model set is assessed on them once, in Module 8, with the project's prior exposure to those dates disclosed in `reports/preregistration.md`. Module 8 also scores the frozen models once on the months after the data snapshot, which were downloaded for the first time on the day of that run. Module 9 is the registered secondary analysis of the VIX level, run once on the evaluation set after the primary analysis was written up; it is outside the verdicts. The reasoning behind every design choice is in `reports/decisions_log.md`; results worth remembering are in `reports/findings_log.md`; every model fit is logged in `reports/experiments.md`.

## Repository structure

```
notebooks/   numbered analysis notebooks (read in order)
src/         reusable code: data acquisition, evaluation helpers, features, models, the walk-forward pipeline, the trading rule, the secondary analysis, shared figure style
data/        raw and processed series (regenerate via src/data.py)
reports/     findings & decisions logs, experiment ledger, pre-registration, figures, final writeup
```

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/data.py
```
