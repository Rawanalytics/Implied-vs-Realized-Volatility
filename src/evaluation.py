"""Evaluation helpers for the protocol (notebook 02) and every notebook after it; 01 uses the windows for sample consistency.

Target construction, leakage-safe splitting, naive benchmarks and loss functions.
Written in notebook 02 (evaluation design); later notebooks import from here
instead of re-deriving.

Conventions: `rv` and every forecast are annualized volatilities in vol points
(same scale as the VIX); `ret` is the daily log return in decimals.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from statsmodels.stats.multitest import multipletests

# ------------------------------------------------------------ evaluation windows
# Chosen on 2026-09-05; the protocol was frozen in the first commit (2026-11-23).
# Dates refer to forecast origins.
# Three sets, standard ML meaning: training set (01-05, model development), the
# evaluation set (06, the walk-forward comparison, scored once),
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
EVAL_LABEL_END = "2025-07-24"  # last date notebook 06 may load: the label of the last evaluation origin ends here, so no data from the test set is read
FORECAST_FLOOR = 1.0        # vol points; qlike() raises any forecast below this to it (a zero or negative forecast has no QLIKE). Far below the lowest training-set rv (3.47), so it never binds on the benchmarks


# --------------------------------------------------------------------------- target


def make_target(rv, horizon=HORIZON):
    """Forward-looking target: realized vol over the *next* `horizon` trading days.

    `rv` at date t is the trailing window ending at t. The window that starts at
    t+1 ends at t+horizon, so the target at t is `rv` shifted back by `horizon`.
    The last `horizon` rows are NaN: their future hasn't happened yet.
    """
    return rv.shift(-horizon)


def eval_split(df, eval_start=EVAL_START, eval_end=EVAL_END, horizon=HORIZON):
    """Chronological training/evaluation split with the last `horizon` training rows dropped.

    A target at date t contains returns through t+horizon. Training rows within
    `horizon` days of `eval_start` would therefore contain evaluation-set returns.
    Purging removes them so nothing leaks across the boundary.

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

    For each (train_idx, val_idx) split from `cv` (a TimeSeriesSplit with a gap
    of HORIZON rows, or a PurgedKFold, so overlapping labels can't leak), fit
    `model` on the training rows and predict the validation rows. Returns one
    Series indexed by the validation dates, so every model evaluated with the same
    `cv` is scored on identical rows. With a TimeSeriesSplit, rows before the
    first validation fold get no prediction. `X` is a DataFrame and `y` a Series
    on the same dates; `model` may be a pipeline or a GridSearchCV, which is then
    re-fit (and re-tuned) inside every fold.
    """
    pieces = []
    for train_idx, val_idx in cv.split(X):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])  # fresh copy: no state carried between folds
        preds = fitted.predict(X.iloc[val_idx])
        pieces.append(pd.Series(preds, index=X.index[val_idx]))          # keep the validation dates
    return pd.concat(pieces)


class PurgedKFold:
    """Purged k-fold (Lopez de Prado, 2018, ch. 7) - the robustness check registered in
    reports/preregistration.md (Amendments, 2026-11-29). Never used for model selection.

    `n_splits` contiguous blocks of rows, each validated once; the model trains on the
    other blocks, before and after it. Rows are assumed to be in time order. For
    each validation block, two kinds of training rows are removed:
      purge   - the `horizon` rows just before the block (their labels run into it)
      embargo - the `embargo` rows just after the block (their features use returns from inside it)
    Same interface as the sklearn splitters, so `oof_predictions` accepts it.
    """

    def __init__(self, n_splits=5, horizon=HORIZON, embargo=63):
        """Store the number of blocks, the label horizon (the purge) and the embargo, all in rows."""
        self.n_splits = n_splits
        self.horizon = horizon
        self.embargo = embargo  # 63 = the longest feature window in notebook 05

    def get_n_splits(self, X=None, y=None, groups=None):
        """Number of folds (sklearn's splitter interface)."""
        return self.n_splits

    def split(self, X, y=None, groups=None):
        """Yield (train_idx, val_idx) as arrays of row positions, one pair per block."""
        rows = np.arange(len(X))
        for block in np.array_split(rows, self.n_splits):  # contiguous, near-equal blocks in time order
            start, end = block[0], block[-1]
            # keep rows that end their label before the block (purge) or start past the embargo after it
            keep = (rows < start - self.horizon) | (rows > end + self.embargo)
            yield rows[keep], block


def check_purged_split(cv, X, horizon=HORIZON, embargo=63):
    """Assert the leakage rules of a purged k-fold on `X` (rows in time order).

    Per fold: train and validation rows are disjoint; the validation block is
    contiguous; every training row before the block has its label (row + horizon)
    end before the block starts; every training row after the block starts more than
    `embargo` rows past its end. Across folds, every row is validated exactly once.
    Raises AssertionError on a violation; returns the number of folds checked.
    """
    n = len(X)
    validated = []
    for k, (train, val) in enumerate(cv.split(X)):
        train, val = np.asarray(train), np.asarray(val)
        start, end = val.min(), val.max()
        assert len(np.intersect1d(train, val)) == 0, f"fold {k}: train and validation rows overlap"
        assert np.array_equal(np.sort(val), np.arange(start, end + 1)), f"fold {k}: validation block is not contiguous"
        before, after = train[train < start], train[train > end]
        assert (before + horizon < start).all(), f"fold {k}: a training label reaches into the validation block"
        assert (after > end + embargo).all(), f"fold {k}: a training row sits inside the embargo"
        validated.append(val)
    all_val = np.concatenate(validated)
    assert len(all_val) == n and len(np.unique(all_val)) == n, "every row must be validated exactly once"
    return len(validated)


# ----------------------------------------------------------------- naive benchmarks


def random_walk_forecast(rv):
    """Random walk with no drift: 'the next 21 days will look like the last 21', forecast = today's trailing rv.

    No drift term is added (no average past change), so the forecast is exactly the last observation.
    """
    return rv


def expanding_mean_forecast(rv):
    """Long-run average using only data up to each date.

    Expanding, not full-sample: a full-sample mean would peek at the future.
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


def qlike_loss(actual, forecast):
    """QLIKE loss at each date (the quantity `qlike` averages): v/q - ln(v/q) - 1 with v = actual**2, q = forecast**2.

    Forecasts below FORECAST_FLOOR are raised to it first. Needed per date for the Diebold-Mariano tests.
    """
    a2 = actual**2
    f2 = np.maximum(forecast, FORECAST_FLOOR)**2   # floor: the ratio a2/f2 needs a positive forecast
    return a2/f2 - np.log(a2/f2) - 1


def qlike(actual, forecast):
    """QLIKE loss on the variance scale (inputs are vols).

    mean( a2/f2 - ln(a2/f2) - 1 ), with a2 = actual**2 and f2 = forecast**2.
    Zero when the forecast is exact; penalizes under-forecasting more than
    over-forecasting; robust to noisy volatility proxies (Patton, 2011).
    Forecasts below FORECAST_FLOOR are raised to it first.
    """
    return qlike_loss(actual, forecast).mean()


# --------------------------------------------------------------------- inference (notebook 06)


def dm_test(loss_a, loss_b, bandwidth=HORIZON):
    """Diebold-Mariano test of forecast A against forecast B on a loss series, with HAC inference.

    The loss differential d_t = loss_a - loss_b is regressed on a constant with a Newey-West (Bartlett)
    covariance of `bandwidth` lags; the overlap of 21-day labels makes d_t autocorrelated, which is why the
    bandwidth is one horizon. A negative mean means A has the lower loss. Returns a dict with the mean
    differential, its standard error, the z statistic, the two-sided p-value and a 95% confidence interval.
    """
    d = (loss_a - loss_b).dropna()
    fit = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": bandwidth})
    low, high = fit.conf_int()[0]
    return {"mean_diff": float(fit.params[0]), "se": float(fit.bse[0]), "z": float(fit.tvalues[0]),
            "p": float(fit.pvalues[0]), "ci_low": float(low), "ci_high": float(high), "n": len(d)}


def holm(pvalues, alpha=0.05):
    """Holm step-down correction. Returns (reject flags, adjusted p-values) as arrays, in input order."""
    reject, adjusted, _, _ = multipletests(pvalues, alpha=alpha, method="holm")
    return reject, adjusted


def mincer_zarnowitz(actual_var, forecast_var, bandwidth=HORIZON):
    """Mincer-Zarnowitz regression on the variance scale: actual = a + b * forecast + error.

    HAC (Newey-West) inference. A forecast that is unbiased and efficient has a = 0 and b = 1; the joint
    Wald test of those two restrictions is returned with the estimates.
    """
    frame = pd.concat([actual_var, forecast_var], axis=1, keys=["actual", "forecast"]).dropna()
    fit = sm.OLS(frame["actual"], sm.add_constant(frame["forecast"])).fit(cov_type="HAC", cov_kwds={"maxlags": bandwidth})
    wald = fit.wald_test("const = 0, forecast = 1", use_f=False, scalar=True)
    return {"a": float(fit.params["const"]), "b": float(fit.params["forecast"]),
            "wald_chi2": float(wald.statistic), "p": float(wald.pvalue)}


def encompassing(actual_var, vix_var, model_var, bandwidth=HORIZON):
    """Forecast-encompassing regression on the variance scale: actual = a + b_vix * VIX + b_model * model + error.

    HAC inference. A significant b_model means the model carries information about realized variance that
    the VIX does not. Returns the coefficients, their z statistics and p-values.
    """
    frame = pd.concat([actual_var, vix_var, model_var], axis=1, keys=["actual", "vix", "model"]).dropna()
    fit = sm.OLS(frame["actual"], sm.add_constant(frame[["vix", "model"]])).fit(cov_type="HAC", cov_kwds={"maxlags": bandwidth})
    return {"b_vix": float(fit.params["vix"]), "b_model": float(fit.params["model"]),
            "z_vix": float(fit.tvalues["vix"]), "z_model": float(fit.tvalues["model"]),
            "p_vix": float(fit.pvalues["vix"]), "p_model": float(fit.pvalues["model"])}
