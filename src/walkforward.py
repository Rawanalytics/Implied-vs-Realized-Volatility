"""Walk-forward forecasting for notebook 06, following the frozen protocol (reports/preregistration.md).

Design: forecast origins are processed in blocks of 21 trading days. At the first origin of each block the
model's parameters are refit on an expanding window of everything known at that date; for the rest of the
block the parameters stay fixed and only the state (features, filtered volatility) moves forward, so a
forecast is made every day. Hyperparameters are fixed beforehand (notebook 05) and never re-tuned here.

A supervised model's training rows at a refit date r are those whose 21-day label had matured by r: rows
i <= pos(r) - HORIZON (the purge). Forecast row t covers returns t+1 ... t+21, the same window as the
target `rv.shift(-21)`.

Estimation follows the amendment of 2026-12-05: the supervised models passed in by the notebook, the calibrated
VIX and ARIMA are estimated by minimizing QLIKE (`src/models.py`); the GARCH family by Gaussian maximum
likelihood, which is the same criterion on daily returns. The earlier fits (least squares, maximum-likelihood
ARIMA) are still produced, as comparison rows.

Every function takes only data dated up to the last origin's label end; nothing here reads the test set.
"""

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

from src.evaluation import FORECAST_FLOOR, HORIZON
from src.models import QlikeLinear, arima_multistep, arima_qlike_fit

TRADING_DAYS = 252


def blocks(origins, every=HORIZON):
    """Consecutive blocks of `every` origin dates; the model is refit at the first date of each block."""
    return [origins[i:i + every] for i in range(0, len(origins), every)]


# ------------------------------------------------------------------ supervised models


def supervised_walk_forward(fit_predict, X, y, origins, every=HORIZON, horizon=HORIZON):
    """Expanding-window walk-forward for a supervised model.

    `fit_predict(X_train, y_train, X_new)` fits a model on the training rows and returns predictions for
    X_new (array-like). X holds features at every date (NaN where a window is not yet full) and y the
    21-day-ahead target (NaN for the last `horizon` rows). At each block's first origin r the training rows
    are those with matured labels (position <= pos(r) - horizon) and complete features.
    Returns a Series of forecasts indexed by origin date.
    """
    X = X.reindex(y.index)                                  # one calendar for features and labels: positions must agree
    position = {date: i for i, date in enumerate(y.index)}
    pieces = []
    for block in blocks(origins, every):
        last_train = position[block[0]] - horizon           # the label of row i is known at r iff i + horizon <= r
        X_train, y_train = X.iloc[:last_train + 1], y.iloc[:last_train + 1]
        keep = X_train.notna().all(axis=1) & y_train.notna()
        predictions = fit_predict(X_train[keep], y_train[keep], X.loc[block])
        pieces.append(pd.Series(np.asarray(predictions), index=block))
    return pd.concat(pieces)


def calibrated_vix_fit_predict(X_train, y_train, X_new):
    """Least-squares calibration of the VIX (the comparison row): regress realized variance on implied variance
    (both in decimals, so (vol/100)**2), then forecast with the fitted line. Returns vol points; the variance
    forecast is floored at the square of FORECAST_FLOOR so it stays positive."""
    implied = (X_train["vix"] / 100) ** 2
    realized = (y_train / 100) ** 2
    slope, intercept = np.polyfit(implied, realized, 1)
    variance = intercept + slope * (X_new["vix"] / 100) ** 2
    return 100 * np.sqrt(np.maximum(variance, (FORECAST_FLOOR / 100) ** 2))


def calibrated_vix_qlike_fit_predict(X_train, y_train, X_new):
    """The calibrated VIX with its line estimated by QLIKE: forecast variance = intercept + slope * implied
    variance, both non-negative, chosen to minimize QLIKE on the training rows. Returns vol points. The
    non-negative intercept keeps the forecast positive at any VIX level, so no floor is needed."""
    return QlikeLinear().fit(X_train[["vix"]], y_train).predict(X_new[["vix"]])


# ------------------------------------------------------------------ GARCH family by simulation


def pathwise_forecasts(simulated_returns_pct):
    """Turn simulated daily returns (percent; shape origins x paths x horizon) into forecast statistics.

    The registered target statistic - the annualized sample standard deviation (ddof = 1) of the 21 returns -
    is computed on every simulated path. The variance forecast scored by QLIKE is the mean of the pathwise
    variances (returned as a vol: its square root); the vol forecast scored by RMSE and MAE is the mean of the
    pathwise vols; the interval is the 2.5 and 97.5 percentiles of the pathwise vols.
    """
    path_vol = np.std(simulated_returns_pct, axis=2, ddof=1) * np.sqrt(TRADING_DAYS)   # origins x paths
    return pd.DataFrame({
        "qlike_vol": np.sqrt((path_vol ** 2).mean(axis=1)),
        "vol": path_vol.mean(axis=1),
        "lo": np.percentile(path_vol, 2.5, axis=1),
        "hi": np.percentile(path_vol, 97.5, axis=1),
    })


def arch_walk_forward(ret_pct, origins, spec, every=HORIZON, horizon=HORIZON, simulations=1000, seed=0):
    """Walk-forward for a GARCH-family model with simulated multi-step forecasts.

    `spec` is the keyword arguments of arch_model (for example dict(vol="EGARCH", p=1, o=1, q=1)); the mean is
    constant and innovations are normal, as in notebook 04. At each block's first origin the parameters are
    estimated on returns through that date; the block's forecasts then use those parameters with the variance
    recursion updated daily (`fix`), simulating `simulations` paths of `horizon` returns from every origin.
    Shocks are seeded per block, so a run reproduces exactly. Returns a DataFrame indexed by origin with the
    columns of `pathwise_forecasts`.
    """
    pieces = []
    for b, block in enumerate(blocks(origins, every)):
        fitted = arch_model(ret_pct.loc[:block[0]], dist="normal", **spec).fit(disp="off")
        model = arch_model(ret_pct.loc[:block[-1]], dist="normal", **spec)   # data through the block's last origin
        fixed = model.fix(fitted.params)
        rng = np.random.RandomState(seed + b).standard_normal
        forecast = fixed.forecast(horizon=horizon, start=block[0], method="simulation",
                                  simulations=simulations, rng=rng, reindex=False)
        stats = pathwise_forecasts(forecast.simulations.values)
        stats.index = ret_pct.loc[block[0]:block[-1]].index   # one row per trading day, first origin to last
        pieces.append(stats.loc[block])                       # the block may skip a day (an origin dropped upstream)
    return pd.concat(pieces)


# ------------------------------------------------------------------ ARIMA


def arima_walk_forward(log_rv, origins, order=(6, 1, 7), every=HORIZON, horizon=HORIZON):
    """Walk-forward for ARIMA on log realized volatility, as specified in notebook 03, under two estimators.

    At each block's first origin the model is fit by maximum likelihood on log_rv through that date (starting
    from the previous block's estimates), and then re-estimated by QLIKE starting from those estimates
    (`models.arima_qlike_fit`: the coefficients and a scale on the variance forecast minimize the QLIKE of the
    `horizon`-step forecast over the origins whose labels had matured). Within the block both sets of
    estimates are held fixed and the filter runs forward, so each origin's forecast conditions on that day's data.

    Returns a DataFrame of vol forecasts indexed by origin:
      "qlike"       sqrt(scale) * exp(forecast of the log level), with the QLIKE estimates;
      "likelihood"  exp(forecast of the log level) with the maximum-likelihood estimates and no
                    retransformation correction, as in notebook 03 (the comparison row).
    `attrs` hold the number of refits, how many likelihood fits reported a convergence warning, in how many
    refits the two QLIKE searches ended more than half a percent apart, the largest such gap, and the QLIKE scale
    at the first and last refit.
    """
    values = log_rv.reset_index(drop=True)                 # integer positions: no date-frequency warnings
    position = {date: i for i, date in enumerate(log_rv.index)}
    start_params = None
    pieces, n_blocks, n_warned, n_unconverged, scales, gaps = [], 0, 0, 0, [], []
    for block in blocks(origins, every):
        first, last = position[block[0]], position[block[-1]]
        rows = [position[date] for date in block]
        with warnings.catch_warnings(record=True) as caught:      # counted, not printed: one line in the notebook
            warnings.simplefilter("always")
            fit = ARIMA(values.iloc[:first + 1], order=order).fit(start_params=start_params)
        n_blocks += 1
        n_warned += any(issubclass(w.category, ConvergenceWarning) for w in caught)
        start_params = fit.params.to_numpy()
        results = ARIMA(values.iloc[:last + 1], order=order).smooth(fit.params)   # fixed estimates, data through the block
        likelihood = []
        for i in rows:
            path = results.get_prediction(start=i + 1, end=i + horizon, dynamic=0).predicted_mean
            likelihood.append(float(np.exp(path.iloc[-1])))

        with warnings.catch_warnings():                           # the search may probe poor parameter values
            warnings.simplefilter("ignore")
            qlike_params, scale, info = arima_qlike_fit(values.iloc[:first + 1].to_numpy(), order, horizon, start_params)
            block_model = ARIMA(values.iloc[:last + 1].to_numpy(), order=order)
            log_forecast = arima_multistep(block_model, qlike_params, horizon)[rows]
        n_unconverged += not info["converged"]
        scales.append(scale)
        gaps.append(info["gap"])
        pieces.append(pd.DataFrame({"qlike": np.sqrt(scale) * np.exp(log_forecast), "likelihood": likelihood}, index=block))
    result = pd.concat(pieces)
    result.attrs.update(refits=n_blocks, convergence_warnings=n_warned, qlike_unconverged=n_unconverged,
                        qlike_gap_max=max(gaps), qlike_scale_first=scales[0], qlike_scale_last=scales[-1])   # read by the notebook
    return result


# ------------------------------------------------------------------ forecast combinations


def qlike_simplex_weights(forecast_var, realized_var):
    """Combination weights (non-negative, summing to 1) that minimize the mean QLIKE of the weighted variance forecast.

    `forecast_var` holds one column of variance forecasts per component (decimal variance, so (vol/100)**2) and
    `realized_var` the matching realized variance. The combined forecast is the weighted average of the columns,
    floored at the square of FORECAST_FLOOR like every QLIKE score. Starts from equal weights.
    """
    q_matrix = forecast_var.to_numpy()
    v = realized_var.to_numpy()
    floor = (FORECAST_FLOOR / 100) ** 2
    k = q_matrix.shape[1]

    def loss(w):
        """Mean QLIKE of the weighted variance forecast for the weights w."""
        ratio = v / np.maximum(q_matrix @ w, floor)
        return np.mean(ratio - np.log(ratio) - 1)

    result = minimize(loss, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return result.x
