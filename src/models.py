"""Estimators that minimize QLIKE, the project's primary loss (reports/preregistration.md, amendment of 2026-12-05).

For a realized variance v and a forecast variance q, QLIKE is  v/q - ln(v/q) - 1 . It is half the unit deviance
of the Gamma distribution, so fitting a model by QLIKE is Gamma regression, and gradient boosting trained on the
Gamma deviance minimizes the same quantity.

Interfaces are in annualized vol points, the scale of `rv` and the VIX: features and targets go in as
volatilities and forecasts come out as volatilities. The variance scale, (vol / 100) ** 2, is internal.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA


def to_variance(vol):
    """Annualized vol points to decimal variance."""
    return (np.asarray(vol, dtype=float) / 100) ** 2


def to_vol(variance):
    """Decimal variance to annualized vol points."""
    return 100 * np.sqrt(variance)


# ------------------------------------------------------------------ linear models (HAR-RV, Lasso-HAR, calibrated VIX)


class QlikeLinear(RegressorMixin, BaseEstimator):
    """Linear model for the variance forecast, estimated by minimizing QLIKE.

    The volatility features are squared to the variance scale and the forecast variance is

        q = intercept + sum_j coef_j * x_j ,   intercept > 0 ,  coef_j >= 0 ,

    which keeps q positive whatever the features are. The estimates minimize

        mean(v / q - ln(v / q) - 1) + alpha * sum_j coef_j

    with each feature scaled to unit standard deviation and the target to unit mean on the training rows, so
    `alpha` means the same for every feature and every sample. `alpha = 0` is plain QLIKE regression (HAR-RV, the
    calibrated VIX); `alpha > 0` is the Lasso analogue: the coefficients are non-negative, so their sum is the L1
    norm, and the penalty sets weak ones to exactly zero.

    Attributes after `fit`: `intercept_` (decimal variance) and `coef_` (variance per unit of squared feature).
    """

    def __init__(self, alpha=0.0):
        """`alpha` is the penalty on the sum of the coefficients; 0 means plain QLIKE regression."""
        self.alpha = alpha

    def fit(self, X, y):
        """Estimate the intercept and the coefficients on the training rows by minimizing penalized QLIKE; returns self."""
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        features, realized = np.atleast_2d(to_variance(X).T).T, to_variance(y)
        feature_scale = features.std(axis=0)
        feature_scale[feature_scale == 0] = 1.0
        target_scale = realized.mean()
        Z, u = features / feature_scale, realized / target_scale   # scaling only: no centering, so q stays positive
        n, k = Z.shape

        def objective(theta):
            """Penalized QLIKE (up to a constant) and its gradient at theta = (intercept, coefficients), in scaled units."""
            q = theta[0] + Z @ theta[1:]
            loss = np.mean(u / q + np.log(q)) + self.alpha * theta[1:].sum()   # QLIKE up to a constant, plus the penalty
            slope = (1 / q - u / q ** 2) / n                                    # derivative of the mean with respect to each q
            return loss, np.concatenate([[slope.sum()], Z.T @ slope + self.alpha])

        bounds = [(1e-8, None)] + [(0.0, None)] * k
        starts = [np.concatenate([[0.5], 0.5 / (k * Z.mean(axis=0))]),   # half the level from the intercept, half from the features
                  np.concatenate([[1.0], np.zeros(k)])]                  # the constant forecast
        fits = [minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-10}) for start in starts]
        best = min(fits, key=lambda fit: fit.fun)                        # the loss is not convex in general: keep the better start
        self.intercept_ = float(best.x[0] * target_scale)
        self.coef_ = best.x[1:] * target_scale / feature_scale
        self.n_features_in_ = k
        return self

    def predict(self, X):
        """Forecast in vol points: the square root of the fitted variance line."""
        features = np.atleast_2d(to_variance(X).T).T
        return to_vol(self.intercept_ + features @ self.coef_)


# ------------------------------------------------------------------ gradient boosting


def qlike_boosting(**params):
    """Gradient boosting trained on the Gamma deviance of the variance target, which is twice the QLIKE loss.

    scikit-learn's `GradientBoostingRegressor` offers no such loss; its histogram-based estimator does. The
    wrapper squares the target to the variance scale for training and returns forecasts in vol points, so the
    model is used like any other regressor here. In a grid search the settings are addressed as
    `regressor__max_iter`, `regressor__max_depth` and `regressor__learning_rate`. Early stopping is off: it
    would hold out a shuffled validation set, which leaks with overlapping labels.
    """
    booster = HistGradientBoostingRegressor(loss="gamma", early_stopping=False, random_state=0, **params)
    return TransformedTargetRegressor(regressor=booster, func=to_variance, inverse_func=to_vol, check_inverse=False)


# ------------------------------------------------------------------ ARIMA


def arima_multistep(model, params, horizon):
    """Forecasts of the modelled series `horizon` steps ahead of every time index, for the given parameters.

    Element i is the forecast of x[i + horizon] made with data through i: the Kalman filter's filtered state at
    i, carried forward `horizon` steps by the transition matrix and read through the design vector. That formula
    leaves out trend terms, so a model that has one is refused (the project's ARIMA has none).
    """
    if model.k_trend:
        raise ValueError("arima_multistep handles models without a trend term only")
    filtered = model.filter(params, return_ssm=True).filtered_state           # states x time
    # statsmodels returns these matrices without the time axis when they are constant; atleast_3d handles both
    transition, design = (np.atleast_3d(model.ssm[name])[:, :, 0] for name in ("transition", "design"))
    return (design @ np.linalg.matrix_power(transition, horizon) @ filtered).ravel()


_UNUSABLE = 1e6   # returned where the ARIMA objective cannot be evaluated or explodes, so a line search backs off


def arima_qlike_fit(values, order, horizon, start_params, burn=252, maxiter=300, steps=(1e-8, 1e-6), max_passes=5, tol=1e-5):
    """Estimate ARIMA coefficients by minimizing the QLIKE of the `horizon`-step-ahead variance forecast.

    `values` is log realized volatility through the refit date. The forecast variance from origin i is
    scale * exp(2 * forecast of the log), and the realized variance is exp(2 * values[i + horizon]); only origins
    whose label has matured (i + horizon inside `values`) are used, after `burn` observations that let the
    filter settle. For given coefficients the QLIKE-optimal scale is the mean ratio of realized to forecast
    variance, which makes QLIKE equal to  ln(mean ratio) - mean(ln ratio) ; that is the objective. The search
    starts from `start_params` (the maximum-likelihood estimates) and keeps the model stationary and
    invertible through statsmodels' parameter transformation. The innovation variance does not affect the
    forecast and stays at its starting value.

    The objective has flat stretches, and a quasi-Newton search with numerical derivatives can stop on one
    while reporting success. Three safeguards, all checked on the training set: the objective is capped at a
    large finite value where it explodes or cannot be evaluated, so a line search that probes such a point backs
    off instead of giving up; each search is restarted from where it stopped until a pass improves the objective
    by less than `tol`; and the search is run once for each finite-difference step in `steps`, from the same
    starting point, with the better solution kept. Two searches that end at the same value are the evidence
    that neither stalled.

    Returns the coefficients (statsmodels order: AR, MA, innovation variance), the scale, and a dict with the
    objective at the start and at the solution, the value each search reached, their relative `gap`, the total
    iteration count, and `converged` (True when the searches agree to within half a percent).
    """
    values = np.asarray(values, dtype=float)
    model = ARIMA(values, order=order)
    origins = np.arange(burn, len(values) - horizon)
    log_realized = 2 * values[origins + horizon]
    start = model.untransform_params(np.asarray(start_params, dtype=float))   # the transformed search space
    fixed = start[-1]                                                          # the innovation variance

    def log_ratio(free):
        """Log of realized variance over forecast variance at every training origin, for the free parameters."""
        params = model.transform_params(np.append(free, fixed))
        return log_realized - 2 * arima_multistep(model, params, horizon)[origins]

    def objective(free):
        """QLIKE of the forecast once its best scale is applied; a large constant where the filter fails."""
        try:
            ratio = log_ratio(free)
        except np.linalg.LinAlgError:                # the filter can fail at extreme parameter values
            return _UNUSABLE
        value = logsumexp(ratio) - np.log(len(ratio)) - ratio.mean()
        return float(value) if np.isfinite(value) and value < _UNUSABLE else _UNUSABLE

    def search(step):
        """One quasi-Newton search with the given finite-difference step, restarted until it stops improving."""
        point, value, iterations = start[:-1], start_value, 0
        for _ in range(max_passes):
            result = minimize(objective, point, method="L-BFGS-B", options={"maxiter": maxiter, "eps": step})
            iterations += int(result.nit)
            gain = value - result.fun
            if result.fun < value:
                point, value = result.x, float(result.fun)
            if gain < tol:
                break
        return value, point, iterations

    start_value = objective(start[:-1])
    searches = [search(step) for step in steps]
    value, point, _ = min(searches, key=lambda found: found[0])
    reached = [found[0] for found in searches]
    gap = max(reached) / min(reached) - 1
    params = model.transform_params(np.append(point, fixed))
    ratio = log_ratio(point)
    scale = float(np.exp(logsumexp(ratio) - np.log(len(ratio))))
    info = {"qlike_start": start_value, "qlike": value, "reached": reached, "gap": float(gap),
            "iterations": sum(found[2] for found in searches), "converged": bool(gap <= 0.005)}
    return params, scale, info
