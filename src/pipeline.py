"""The forecasts and tables of notebook 06 as functions, so that notebook 08 can roll the frozen model set through
other windows under the same rules (reports/preregistration.md, "Reserved data" and the amendments of 2026-12-05).

`walk_forward_forecasts` repeats notebook 06's forecast cells: the naive benchmarks, the VIX and the calibrated
VIX, the models estimated by QLIKE and their earlier fits, the GARCH family by simulation, ARIMA under both
estimators, and the two forecast combinations. Every setting below is the one notebook 06 used; none is chosen
here. On a window inside the training set the function reproduces notebook 06's own code to the last printed
digit (checked before notebook 08 was run).

The table helpers (`score_table`, `dm_table`, `loss_effect_table`) repeat notebook 06's tables. `splice` and
`compare_overlap` join the data snapshot to a later pull without changing any date the snapshot covers.
"""

import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import evaluation as ev
from src import features as ft
from src import models as md
from src import walkforward as wf

# Settings fixed in notebook 05 and used by notebook 06 (its setup cell)
LASSO_ALPHA = 10 ** -4                                                    # Lasso-HAR penalty, QLIKE fit
GB_PARAMS = dict(max_iter=600, max_depth=1, learning_rate=0.01)           # boosting, QLIKE fit
GB_NO_IV_PARAMS = dict(max_iter=600, max_depth=1, learning_rate=0.01)     # boosting without implied-vol features
LASSO_LS_ALPHA = 10 ** -2.5                                               # comparison row: squared-error Lasso
GB_LS_PARAMS = dict(n_estimators=300, max_depth=1, learning_rate=0.03)    # comparison row: squared-error boosting
HISTORY_START = "2009-08-24"   # first origin of the forecast history behind the combination weights
ARCH_SPECS = {
    "egarch": dict(vol="EGARCH", p=1, o=1, q=1),
    "garch": dict(vol="GARCH", p=1, q=1),
    "gjr": dict(vol="GARCH", p=1, o=1, q=1),
}
COMPONENTS = ["har", "boosting", "egarch", "vix"]   # members of the forecast combinations

# The comparison families of notebook 06
PRIMARY = ["egarch", "har", "boosting"]
SECONDARY = ["arima", "lasso", "boosting_no_iv", "garch", "gjr", "vix_calibrated", "combo_equal", "combo_estimated"]
LOSS_PAIRS = {"HAR-RV": ("har", "har_ls"), "Lasso-HAR": ("lasso", "lasso_ls"), "Boosting": ("boosting", "boosting_ls"),
              "ARIMA": ("arima", "arima_ml"), "Calibrated VIX": ("vix_calibrated", "vix_calibrated_ls")}


# ------------------------------------------------------------------ the model set


def variance(vol):
    """Volatility in vol points to variance as a decimal, (vol / 100) ** 2, keeping the pandas index."""
    return (vol / 100) ** 2


def fit_har(X_train, y_train, X_new):
    """HAR-RV fit by QLIKE on the training rows; forecasts for the new rows in vol points."""
    return md.QlikeLinear().fit(X_train, y_train).predict(X_new)


def fit_lasso(X_train, y_train, X_new):
    """Lasso-HAR fit by QLIKE, with the penalty fixed in notebook 05."""
    return md.QlikeLinear(alpha=LASSO_ALPHA).fit(X_train, y_train).predict(X_new)


def fit_boosting(X_train, y_train, X_new):
    """Gradient boosting trained on QLIKE (Gamma deviance), with the settings fixed in notebook 05."""
    return md.qlike_boosting(**GB_PARAMS).fit(X_train, y_train).predict(X_new)


def fit_boosting_no_iv(X_train, y_train, X_new):
    """The same boosting model without the four implied-vol features (the ablation)."""
    model = md.qlike_boosting(**GB_NO_IV_PARAMS).fit(X_train.drop(columns=ft.IV_COLS), y_train)
    return model.predict(X_new.drop(columns=ft.IV_COLS))


def fit_linear(X_train, y_train, X_new):
    """Least squares on the volatility scale - the fit HAR-RV had before the amendment."""
    return LinearRegression().fit(X_train, y_train).predict(X_new)


def fit_lasso_ls(X_train, y_train, X_new):
    """Squared-error Lasso on standardized windows - the fit Lasso-HAR had before the amendment."""
    return make_pipeline(StandardScaler(), Lasso(alpha=LASSO_LS_ALPHA, max_iter=10000)).fit(X_train, y_train).predict(X_new)


def fit_boosting_ls(X_train, y_train, X_new):
    """Squared-error gradient boosting on the volatility scale - the fit boosting had before the amendment."""
    return GradientBoostingRegressor(random_state=0, **GB_LS_PARAMS).fit(X_train, y_train).predict(X_new)


def walk_forward_forecasts(spx, vix, vix3m, vvix, origin_start, origin_end):
    """Every forecast of notebook 06 for the origins from `origin_start` to `origin_end`.

    Runs `_forecasts` and adds one entry to its result: "warnings", the library warnings Python would have
    shown on the way (its usual filters apply), as "Category: message" with a count each. They are recorded
    here so that the notebook can print them itself.
    """
    with warnings.catch_warnings(record=True) as caught:
        result = _forecasts(spx, vix, vix3m, vvix, origin_start, origin_end)
    result["warnings"] = dict(Counter(f"{w.category.__name__}: {str(w.message).splitlines()[0][:120]}" for w in caught))
    return result


def _forecasts(spx, vix, vix3m, vvix, origin_start, origin_end):
    """The forecasts behind `walk_forward_forecasts`.

    The four series must already be cut at the last date the window may use (the label end of its last origin):
    nothing later is read. Models are refit at the first origin of each block of 21 origins of this window, on
    everything known at that date, as in notebook 06. An origin is scored only if every feature exists on that
    date; any origin left out for a missing value is counted (the evaluation set had none). Blocks are formed
    over the scored origins, so after an origin is left out the next refit falls one trading day later. Every
    forecast must be a finite number at every scored origin, or the function stops.

    Returns a dict:
      "fq", "fv"     forecasts scored by QLIKE and by RMSE / MAE / MAPE (dicts of Series indexed by origin);
      "actual"       the target at the origins;
      "simulated"    the simulation statistics of the GARCH family (for interval coverage);
      "arima"        the attributes of the ARIMA walk-forward (refits, warnings, search agreement, scale);
      "weights"      the estimated combination weights at each refit;
      "dropped"      (window origins, history origins) left out for a missing feature, and the history's size.
    """
    ret = np.log(spx.dropna()).diff().dropna()
    rv = 100 * np.sqrt(252) * ret.rolling(21).std().dropna()
    target = ev.make_target(rv)

    har_X = ft.har_features(ret, rv)
    lasso_X = ft.window_features(ret)
    gb_X = ft.boosting_features(ret, rv, vix, vix3m, vvix)

    window = rv.loc[origin_start:origin_end].index
    usable = gb_X.loc[window].notna().all(axis=1)
    origins = window[usable.to_numpy()]
    actual = target.loc[origins]
    assert actual.notna().all(), "every origin needs a complete 21-day label inside the data passed in"

    fq, fv = {}, {}

    def keep(name, forecast, forecast_v=None):
        """Store a forecast; the RMSE / MAE version defaults to the same series."""
        fq[name] = forecast
        fv[name] = forecast
        if forecast_v is not None:
            fv[name] = forecast_v

    # Naive benchmarks, the VIX and the calibrated VIX
    keep("random_walk", ev.random_walk_forecast(rv).loc[origins])
    keep("hist_mean", ev.expanding_mean_forecast(rv).loc[origins])
    keep("ewma", ev.ewma_forecast(ret).loc[origins])
    keep("vix", vix.loc[origins])
    vix_X = pd.DataFrame({"vix": vix})
    keep("vix_calibrated", wf.supervised_walk_forward(wf.calibrated_vix_qlike_fit_predict, vix_X, target, origins))
    keep("vix_calibrated_ls", wf.supervised_walk_forward(wf.calibrated_vix_fit_predict, vix_X, target, origins))

    # Models estimated by QLIKE, then their earlier squared-error fits
    keep("har", wf.supervised_walk_forward(fit_har, har_X, target, origins))
    keep("lasso", wf.supervised_walk_forward(fit_lasso, lasso_X, target, origins))
    keep("boosting", wf.supervised_walk_forward(fit_boosting, gb_X, target, origins))
    keep("boosting_no_iv", wf.supervised_walk_forward(fit_boosting_no_iv, gb_X, target, origins))
    keep("har_ls", wf.supervised_walk_forward(fit_linear, har_X, target, origins))
    keep("lasso_ls", wf.supervised_walk_forward(fit_lasso_ls, lasso_X, target, origins))
    keep("boosting_ls", wf.supervised_walk_forward(fit_boosting_ls, gb_X, target, origins))

    # GARCH family by simulation, ARIMA under both estimators
    ret_pct = 100 * ret
    simulated = {name: wf.arch_walk_forward(ret_pct, origins, spec) for name, spec in ARCH_SPECS.items()}
    for name, stats in simulated.items():
        keep(name, stats["qlike_vol"], stats["vol"])
    arima = wf.arima_walk_forward(np.log(rv), origins)
    keep("arima", arima["qlike"])
    keep("arima_ml", arima["likelihood"])

    # Forecast combinations: weights from a forecast history made by the same machinery (origins before this
    # window), then this window's forecasts as their labels mature
    hist_origins = rv.index[(rv.index >= pd.Timestamp(HISTORY_START)) & (rv.index < pd.Timestamp(origin_start))]
    complete = gb_X.loc[hist_origins].notna().all(axis=1)
    dropped = {"window": int((~usable).sum()), "history": int((~complete).sum()), "history origins": len(hist_origins)}
    hist_origins = hist_origins[complete.to_numpy()]
    hist = {
        "har": wf.supervised_walk_forward(fit_har, har_X, target, hist_origins),
        "boosting": wf.supervised_walk_forward(fit_boosting, gb_X, target, hist_origins),
        "egarch": wf.arch_walk_forward(ret_pct, hist_origins, ARCH_SPECS["egarch"])["qlike_vol"],
        "vix": vix.loc[hist_origins],
    }
    history_var = pd.DataFrame({c: variance(hist[c]) for c in COMPONENTS})
    window_var = pd.DataFrame({c: variance(fq[c]) for c in COMPONENTS})
    all_var = pd.concat([history_var, window_var])
    realized_var = variance(target)
    position = {date: i for i, date in enumerate(rv.index)}

    keep("combo_equal", 100 * np.sqrt(window_var.mean(axis=1)))
    estimated, weights_by_block = [], {}
    for block in wf.blocks(origins):
        last_matured = position[block[0]] - ev.HORIZON
        rows = all_var.index[[position[d] <= last_matured for d in all_var.index]]
        weights = wf.qlike_simplex_weights(all_var.loc[rows], realized_var.loc[rows])
        weights_by_block[block[0]] = weights
        estimated.append(window_var.loc[block] @ weights)
    keep("combo_estimated", 100 * np.sqrt(pd.concat(estimated)))

    for name in fq:   # a missing forecast would otherwise drop out of an average without a trace
        for series in (fq[name], fv[name]):
            assert len(series) == len(origins) and np.isfinite(series.to_numpy()).all(), f"{name}: forecast missing at an origin"

    return {"fq": fq, "fv": fv, "actual": actual, "simulated": simulated, "arima": dict(arima.attrs),
            "weights": pd.DataFrame(weights_by_block, index=COMPONENTS).T, "dropped": dropped}


def combine(*results):
    """Stack the forecasts of several windows into one sample (for example the test set and a later block)."""
    names = list(results[0]["fq"])
    return {
        "actual": pd.concat([r["actual"] for r in results]),
        "fq": {name: pd.concat([r["fq"][name] for r in results]) for name in names},
        "fv": {name: pd.concat([r["fv"][name] for r in results]) for name in names},
        "simulated": {name: pd.concat([r["simulated"][name] for r in results]) for name in results[0]["simulated"]},
    }


# ------------------------------------------------------------------ tables


def score_table(actual, fq, fv):
    """RMSE, MAE, MAPE (on the volatility forecasts) and QLIKE (on the variance forecasts), sorted by QLIKE."""
    return pd.DataFrame({
        name: {"RMSE": ev.rmse(actual, fv[name]), "MAE": ev.mae(actual, fv[name]), "MAPE": ev.mape(actual, fv[name]),
               "QLIKE": ev.qlike(actual, fq[name])}
        for name in fq
    }).T.sort_values("QLIKE")


def qlike_losses(actual, fq):
    """QLIKE at each origin for every forecast (the series the Diebold-Mariano tests compare)."""
    return {name: ev.qlike_loss(actual, fq[name]) for name in fq}


def dm_table(loss, models, comparators=("ewma", "vix"), holm=False):
    """Diebold-Mariano tests of each model against each comparator on QLIKE, as in notebook 06 Part 4.

    Bandwidth 21 with the registered sensitivity at 42. With `holm`, both sets of p-values are corrected across
    the rows of the table (the six tests of the primary family).
    """
    rows = []
    for model in models:
        for comparator in comparators:
            short = ev.dm_test(loss[model], loss[comparator], 21)
            long = ev.dm_test(loss[model], loss[comparator], 42)
            rows.append({
                "model": model, "comparator": comparator,
                "QLIKE model": loss[model].mean(), "QLIKE comparator": loss[comparator].mean(),
                "reduction %": 100 * (1 - loss[model].mean() / loss[comparator].mean()),
                "mean diff": short["mean_diff"], "CI low": short["ci_low"], "CI high": short["ci_high"],
                "p (bw 21)": short["p"], "p (bw 42)": long["p"],
            })
    table = pd.DataFrame(rows)
    if holm:
        table["p Holm (bw 21)"] = ev.holm(table["p (bw 21)"].to_numpy())[1]
        table["p Holm (bw 42)"] = ev.holm(table["p (bw 42)"].to_numpy())[1]
    return table


def loss_effect_table(loss, actual, fv):
    """Each QLIKE-estimated forecast against the fit it had before the amendment of 2026-12-05 (notebook 06 Part 4)."""
    rows = {}
    for label, (by_qlike, earlier) in LOSS_PAIRS.items():
        test = ev.dm_test(loss[by_qlike], loss[earlier], 21)
        rows[label] = {
            "QLIKE, fit by QLIKE": loss[by_qlike].mean(), "QLIKE, earlier fit": loss[earlier].mean(),
            "change %": 100 * (loss[by_qlike].mean() / loss[earlier].mean() - 1),
            "CI low": test["ci_low"], "CI high": test["ci_high"], "p (bw 21)": test["p"],
            "RMSE, fit by QLIKE": ev.rmse(actual, fv[by_qlike]), "RMSE, earlier fit": ev.rmse(actual, fv[earlier]),
        }
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------ joining the snapshot to a later pull


def splice(snapshot, pull):
    """The snapshot up to its last value, then the later pull for the dates after it.

    The snapshot supplies every date on which it has a value. A row at its end that holds no value (the source
    had not posted that day when the snapshot was taken) is not a date it covers, so the pull supplies it.
    """
    last = snapshot.dropna().index[-1]
    return pd.concat([snapshot.loc[:last], pull.loc[pull.index > last]])


def compare_overlap(snapshot, pull, tolerance=1e-4):
    """How the later pull differs from the snapshot on the dates both cover.

    Returns the number of shared dates, the dates only one of them has (inside the snapshot's span), on how
    many shared dates one of the two has no value, how many shared values differ by more than `tolerance` in
    relative terms (0.01% by default) and the largest relative difference. Nothing is corrected: the
    snapshot's values are the ones the analysis uses.
    """
    span = pull.loc[:snapshot.index[-1]]
    shared = snapshot.index.intersection(span.index)
    old, new = snapshot.loc[shared], span.loc[shared]
    relative = ((new - old) / old).abs()
    return {
        "shared dates": len(shared),
        "only in snapshot": len(snapshot.index.difference(span.index)),
        "only in pull": len(span.index.difference(snapshot.index)),
        "value missing on one side": int((old.isna() != new.isna()).sum()),
        "values that differ": int((relative > tolerance).sum()),
        "largest relative difference": float(relative.max()),
    }
