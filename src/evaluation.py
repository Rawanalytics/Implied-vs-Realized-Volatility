"""Evaluation helpers for the protocol (notebook 02) and every notebook after it; 01 uses the windows for sample consistency.

Target construction, leakage-safe splitting, naive benchmarks and loss functions.
Written in notebook 02 (evaluation design); later notebooks import from here
instead of re-deriving.

Conventions: `rv` and every forecast are annualized volatilities in vol points
(same scale as the VIX); `ret` is the daily log return in decimals.
"""

import numpy as np
import pandas as pd

# ------------------------------------------------------------ evaluation windows
# Fixed in reports/preregistration.md (2026-09-05). Dates refer to forecast origins.
# Three sets, standard ML meaning: training set (01-05, model development), the
# evaluation set (06, the walk-forward horse race - compared and iterated on),
# and the test set (08, touched exactly once, reported whatever it is).
# Notebooks 01-05 use the training set only (through TRAIN_END): exploration,
# fits, diagnostics and model development. Forecasts on EVAL_START..EVAL_END are
# scored once, in 06, under the protocol. Origins from TEST_START to the last
# complete label are the test set: nothing touches them until the single scoring in 08.
HORIZON = 21
TRAIN_END = "2022-11-18"    # last date of the training set (notebooks 01-05)
EVAL_START = "2022-11-21"   # first forecast origin of the evaluation set (notebook 06)
EVAL_END = "2025-06-24"     # last evaluation origin whose 21-day label ends before the test set; 2025-06-25..2025-07-24 is a one-horizon gap in neither set
TEST_START = "2025-07-25"   # first forecast origin of the test set (notebook 08) - touched once
FORECAST_FLOOR = 1.0        # vol points; qlike() raises any forecast below this to it (a zero or negative forecast has no QLIKE). Far below the lowest training-set rv (3.47), so it never binds on the benchmarks


# --------------------------------------------------------------------------- target


def make_target(rv, horizon=HORIZON):
    """Forward-looking target: realized vol over the *next* `horizon` trading days.

    `rv` at date t is the trailing window ending at t. The window that starts at
    t+1 ends at t+horizon, so the target at t is `rv` shifted back by `horizon`.
    The last `horizon` rows are NaN — their future hasn't happened yet.
    """
    return rv.shift(-horizon)


def eval_split(df, eval_start=EVAL_START, eval_end=EVAL_END, horizon=HORIZON):
    """Chronological training/evaluation split with the last `horizon` training rows dropped.

    A target at date t contains returns through t+horizon. Training rows within
    `horizon` days of `eval_start` would therefore contain evaluation-set returns —
    purging removes them so nothing leaks across the boundary.

    The evaluation set covers origins `eval_start`..`eval_end` inclusive. Rows after
    `eval_end` (the test set) belong to neither set.

    Returns (train, evaluation).
    """
    train = df.loc[df.index < eval_start]      # every row dated before the boundary
    train = train.iloc[:-horizon]              # purge: the last `horizon` labels reach past the boundary
    evaluation = df.loc[eval_start:eval_end]   # .loc slices include both end dates
    return train, evaluation


def test_set(df, start=TEST_START):
    """The reserved rows: origins from `start` onward. Scored once, in notebook 08."""
    return df.loc[start:]


def oof_predictions(model, X, y, cv):
    """Out-of-fold predictions for a chronological cross-validation.

    For each (train_idx, val_idx) split from `cv` — a TimeSeriesSplit with a gap
    of HORIZON rows, so overlapping labels can't leak — fit `model` on the
    training rows and predict the validation rows. Returns one Series indexed by
    the validation dates, so every model evaluated with the same `cv` is scored
    on identical rows. Rows before the first validation fold get no prediction.
    """
    raise NotImplementedError  # written with notebook 05


# ----------------------------------------------------------------- naive benchmarks


def random_walk_forecast(rv):
    """Random walk with no drift: 'the next 21 days will look like the last 21', forecast = today's trailing rv.

    No drift term is added (no average past change), so the forecast is exactly the last observation.
    """
    return rv


def expanding_mean_forecast(rv):
    """Long-run average using only data up to each date.

    Expanding, not full-sample — a full-sample mean would peek at the future.
    """
    return rv.expanding().mean()


def ewma_forecast(ret, lam=0.94):
    """RiskMetrics EWMA volatility, annualized to vol points to match rv.

    Variance recursion: sigma2_t = lam * sigma2_{t-1} + (1 - lam) * r_t**2.
    This is GARCH(1,1) with omega = 0 and alpha + beta = 1 (IGARCH): no mean
    reversion, so the h-step-ahead forecast is just the current level.

    lam = 0.94 is the RiskMetrics value for daily data (J.P. Morgan/Reuters, 1996,
    Technical Document, Sec. 5.3.2): the weighted average, across 480+ series, of the
    decay factors that minimize the RMSE of the variance forecast. It is a fixed
    convention, not tuned here; notebook 02 Part 4.1 scores lam = 0.90 and 0.97.
    """
    # adjust=False gives the plain recursion; alpha is the weight on the newest squared return
    var = ret.pow(2).ewm(alpha=1 - lam, adjust=False).mean()
    return 100 * np.sqrt(252) * np.sqrt(var)


# ------------------------------------------------------------------ loss functions


def rmse(actual, forecast):
    """Root mean squared error, on the vol scale."""
    squared_error = (actual - forecast)**2
    mse = squared_error.mean()
    return np.sqrt(mse)


def mae(actual, forecast):
    """Mean absolute error, on the vol scale."""
    absolute_error = (actual - forecast).abs()
    return absolute_error.mean()


def mape(actual, forecast):
    """Mean absolute percentage error, in percent.

    Reported for continuity with the project brief, never used for a decision:
    it is dominated by calm periods (small actuals) and asymmetric in the wrong
    direction for volatility.
    """
    absolute_error = (actual - forecast).abs()
    absolute_error_percentage = (absolute_error / actual) * 100
    return absolute_error_percentage.mean()


def qlike(actual, forecast):
    """QLIKE loss on the variance scale (inputs are vols).

    mean( a2/f2 - ln(a2/f2) - 1 ), with a2 = actual**2 and f2 = forecast**2.
    Zero when the forecast is exact; penalizes under-forecasting more than
    over-forecasting; robust to noisy volatility proxies (Patton, 2011).
    Forecasts below FORECAST_FLOOR are raised to it first.
    """
    a2 = actual**2
    f2 = np.maximum(forecast, FORECAST_FLOOR)**2   # floor: the ratio a2/f2 needs a positive forecast
    error = a2/f2 - np.log(a2/f2) - 1
    return error.mean()
