"""Feature frames for the machine-learning models, built exactly as in notebook 05.

Notebook 05 builds these frames inline on the training set. Notebook 06 needs the same
features on a longer sample (through the end of the evaluation labels), so the recipes live
here too; `tests` in the notebook 06 setup assert that both give identical frames on the
training set. Every feature at date t uses returns dated t or earlier.

Units: volatilities are annualized vol points (the VIX's scale); `ret` is the daily log
return in decimals.
"""

import numpy as np
import pandas as pd

SCALE = 100 * np.sqrt(252)          # annualizes a daily standard deviation and converts to percent
WINDOWS = [1, 2, 3, 5, 10, 21, 42, 63]  # trading days; 1 day uses |r| (a std needs at least 2 returns)
IV_COLS = ["vix", "vix_minus_rv", "vix3m_minus_vix", "vvix"]  # the implied-vol features of the boosting model


def har_features(ret, rv):
    """HAR-RV features: daily |r|, 5-day and 21-day volatility, all as of the forecast date."""
    return pd.concat(
        [SCALE * ret.abs(), SCALE * ret.rolling(5).std(), rv],
        axis=1, keys=["daily", "weekly", "monthly"],
    )


def window_features(ret):
    """The eight rolling-window volatilities used by Lasso-HAR (columns rv_1d ... rv_63d)."""
    feats = {}
    for w in WINDOWS:
        if w == 1:
            feats[f"rv_{w}d"] = SCALE * ret.abs()
        else:
            feats[f"rv_{w}d"] = SCALE * ret.rolling(w).std()
    return pd.concat(feats, axis=1)


def boosting_features(ret, rv, vix, vix3m, vvix):
    """The 13 boosting features: the eight windows, the implied-vol features and the 5-day return (percent)."""
    windows = window_features(ret)
    feats = {
        **{col: windows[col] for col in windows.columns},
        "vix": vix,
        "vix_minus_rv": vix - rv,
        "vix3m_minus_vix": vix3m - vix,
        "vvix": vvix,
        "ret_5d": 100 * ret.rolling(5).sum(),
    }
    return pd.concat(feats, axis=1, sort=True)
