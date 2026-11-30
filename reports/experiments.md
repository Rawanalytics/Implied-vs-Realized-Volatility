# Experiment Ledger

Every identifiable model fit or search, including the ones dropped — kept so the writeup can report what was attempted, not only what survived. One row per fit or search; approximate or unrecorded values are labeled as such; nothing missing is reconstructed as if observed. Rows A–G were reconstructed on 2026-09-05/06 from the notebook outputs; rows H are retired earlier-draft results kept as exploratory history (see the pre-registration's "Data examined before the confirmatory analysis").

| ID | Notebook | Specification | Sample | Seed | In-sample criterion | Result / output | Kept? | Notes |
|---|---|---|---|---|---|---|---|---|
| A1 | 03 | `auto_arima`, stepwise default (max_p = max_q = 5, KPSS for d) → ARIMA(3,1,3) | `log_rv`, 1990-02 → 2022-11-18 (8,266 obs) | deterministic | AIC ≈ −21,501 (approximate; exact value not retained after the run was superseded) | convergence warning; near-cancelling AR/MA coefficients (ar.L1 0.918, ma.L1 −0.868) | No | search trace not retained |
| A2 | 03 | `auto_arima`, exhaustive (`stepwise=False`, `max_order=None`, max_p = max_q = 10, d chosen by KPSS) → ARIMA(6,1,7) | same | deterministic | AIC −21,523.9 | full trace printed in notebook 03 Part 6 output (≈120 candidates; per-candidate AICs there, not copied here) | Yes — order | ~25 min |
| A3 | 03 | `statsmodels` ARIMA(6,1,7) refit | same | deterministic | AIC −21,532.0 | convergence warning; several coefficients insignificant; forecast path from the training end (Part 9) | Yes — classical baseline | different local optimum from A2 |
| A4 | 03 | `statsmodels` ARIMA(1,1,1), parsimony check | same | deterministic | AIC −21,398.9 | 21-day forecast path flat, like A3 | Diagnostic only | flat path is a property of this differenced fit without drift |
| G1 | 04 | GARCH(1,1), normal innovations | `ret_pct`, 1990-01 → 2022-11-18 (8,286 obs) | deterministic | AIC 22,131.4 | ω 0.0183, α 0.1066, β 0.8794 (α+β 0.986); ω/(1−α−β) → 18.10 annualized vol | No | |
| G2 | 04 | GJR-GARCH(1,1,1), normal | same | deterministic | AIC 21,880.3 | γ 0.1508 (p 5e-9); α 0.0094 (p 0.31) | No | |
| G3 | 04 | EGARCH(1,1,1), normal | same | simulation `rng = RandomState(0).standard_normal` | AIC 21,837.8 | γ −0.1231 (p 1.5e-21), β 0.9744; simulated forecast path from the training end (1,000 paths; √(mean variance) converges ≈ 18.6; exp(ω/(1−β)) → 16.2) | Yes — classical baseline | standardized residuals: LB signed z p 0.11, ARCH-LM p 0.89, LB |z| lag 21 stat 42.8 p 0.003, excess kurtosis 2.06 |
| B1 | 02 | Random walk, no drift (`rv_t`) | training set, origins 1995-01 → 2022-10-20 (7,001 dates) | deterministic | — | RMSE 8.5616 / MAE 5.2862 / MAPE 32.9957% / QLIKE 0.4895 | Yes — naive benchmark | |
| B2 | 02 | Expanding historical mean | same | deterministic | — | 10.5925 / 6.7976 / 45.3030% / 0.8329 | Yes — naive benchmark | |
| B3 | 02 | EWMA, λ = 0.94 (RiskMetrics) | same | deterministic | — | 8.0417 / 4.9270 / 30.9358% / 0.4012 | Yes — locked naive comparator | best naive forecast on all four metrics |
| B4 | 02 | Raw VIX | same | — | — | 8.1851 / 6.0777 / 46.2346% / 0.3278 | Yes — market benchmark | best on QLIKE |
| B5 | 02 | EWMA, λ = 0.90 (sensitivity) | same | deterministic | — | RMSE 7.9768 / QLIKE 0.4327 | No — sensitivity only | |
| B6 | 02 | EWMA, λ = 0.97 (sensitivity) | same | deterministic | — | RMSE 8.3368 / QLIKE 0.4063 | No — sensitivity only | the RiskMetrics value for one-month volatility |
| H1 | 04 (earlier draft) | GARCH(1,1) / GJR / EGARCH, normal, with the original 90%-row split | `ret_pct` through 2022-11-16 | none | AIC 22,125.3 / 21,875.3 / 21,832.6 | coefficients equal to G1–G3 to 3 d.p. | Retired | superseded by the shared split date |
| H2 | 03 (earlier draft) | Static ARIMA(6,1,7) forecast from the single origin 2022-11-18, scored on trailing `rv` | scoring dates 2022-11-21 → 2025-07-24; and → 2026-07-24 | deterministic | — | RMSE 14.7430 / MAE 14.1285 / MAPE 119.95%; through 2026-07-24: 14.9481 / 14.4107 / 125.41% | Retired 2026-09-06 | examined Aug–5 Sep 2026; exposed the evaluation and test sets |
| H3 | 04 (earlier draft) | Static EGARCH simulation forecast from the single origin, scored on trailing `rv` | as H2 | `random_state` (does not seed the simulation) → not reproducible | — | 8.2533 / 6.6007 / 54.03% (train through 2022-11-18); 8.1485 / 6.5357 / 53.55% (train through 2022-11-16); through 2026-07-24: 7.7697 / 6.3603 / 54.95% | Retired 2026-09-06 | as H2 |

Pending rows: every notebook 05 out-of-fold fit, including the ablation and the purged k-fold sensitivity refits; the confirmatory runs on the evaluation set (06); the test-set assessment (08).
