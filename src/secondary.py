"""The registered secondary analysis: forecasts of the VIX level 21 trading days ahead (notebook 09).

reports/preregistration.md ("Secondary analyses") names the models - a random walk, ARIMA, a HAR-style model
on the VIX and gradient boosting - and the scoring, RMSE and MAE on the VIX level. Their settings are carried
over from the primary analysis and were fixed in the protocol's dated note of 2026-12-06, before the run. The
walk-forward scheme is the one of notebook 06 (`src/walkforward.py`): parameters are refit every 21 origins on
an expanding window, and a supervised model trains only on rows whose target had been observed at the refit date.

Units: the VIX and every forecast are in vol points.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

from src.evaluation import HORIZON
from src.walkforward import blocks


def vix_target(vix, horizon=HORIZON):
    """The target of the secondary analysis: the VIX `horizon` trading days after each date.

    `vix` must already be on the trading calendar of the forecast origins. The last `horizon` rows are NaN:
    their target lies after the data end.
    """
    return vix.shift(-horizon)


def vix_har_features(vix):
    """HAR-style features on the VIX: today's level and its 5-day and 21-day averages, as of the forecast date."""
    return pd.concat([vix, vix.rolling(5).mean(), vix.rolling(21).mean()], axis=1, keys=["daily", "weekly", "monthly"])


def boosting_fit_predict(params):
    """A `fit_predict` function for `walkforward.supervised_walk_forward`: squared-error gradient boosting
    with the given settings (number of trees, depth, learning rate) and a fixed seed."""
    def fit_predict(X_train, y_train, X_new):
        """Fit on the training rows, predict the new rows."""
        return GradientBoostingRegressor(random_state=0, **params).fit(X_train, y_train).predict(X_new)
    return fit_predict


def arima_level_walk_forward(log_series, origins, order, every=HORIZON, horizon=HORIZON):
    """Walk-forward for ARIMA on the log of a series, estimated by maximum likelihood.

    The maximum-likelihood half of `walkforward.arima_walk_forward`: at each block's first origin the model is
    fit on `log_series` through that date (starting from the previous block's estimates); within the block the
    estimates are held fixed and the filter runs forward, so each origin's forecast conditions on that day's
    data. The forecast is exp(forecast of the log, `horizon` steps ahead), with no retransformation correction,
    as in notebook 03. Returns a Series indexed by origin; `attrs` hold the number of refits and how many of
    them reported a convergence warning.
    """
    values = log_series.reset_index(drop=True)             # integer positions: no date-frequency warnings
    position = {date: i for i, date in enumerate(log_series.index)}
    start_params, pieces, n_blocks, n_warned = None, [], 0, 0
    for block in blocks(origins, every):
        first, last = position[block[0]], position[block[-1]]
        with warnings.catch_warnings(record=True) as caught:      # counted, not printed: one line in the notebook
            warnings.simplefilter("always")
            fit = ARIMA(values.iloc[:first + 1], order=order).fit(start_params=start_params)
        n_blocks += 1
        n_warned += any(issubclass(w.category, ConvergenceWarning) for w in caught)
        start_params = fit.params.to_numpy()
        results = ARIMA(values.iloc[:last + 1], order=order).smooth(fit.params)   # fixed estimates, data through the block
        forecasts = []
        for date in block:
            i = position[date]
            path = results.get_prediction(start=i + 1, end=i + horizon, dynamic=0).predicted_mean
            forecasts.append(float(np.exp(path.iloc[-1])))
        pieces.append(pd.Series(forecasts, index=block))
    result = pd.concat(pieces)
    result.attrs.update(refits=n_blocks, convergence_warnings=n_warned)   # read by the notebook
    return result
