"""Count the splits of the boosting trees by feature.

One of the 13 boosting features, `vix_minus_rv`, is the VIX minus the 21-day realized volatility, and both of
those are features too. The decisions log (section "`vix - rv` stays in the boosting models") states how often
the fitted trees split on it. This script computes those counts again from the repository.

What it repeats: the tuned boosting model that notebook 05 fits on the whole training set and, in the
walk-forwards of notebooks 06, 08 and 09, the refits of every boosting model that has the column. These are
`boosting`, `boosting_ls`, the boosting walk-forward behind the combination weights and the boosting model of
notebook 09. The data, features, settings and refit dates are the notebooks'. Boosting without the implied-vol
features does not have the column and is not repeated. The grid searches and cross-validation fits of
notebook 05 and the grid search of notebook 09 are not repeated either. The fit functions of `src/pipeline.py`
and `src/secondary.py` return forecasts only, not the fitted model, so each model is built here again with the
same estimator, settings and seed. After each fit the script reads which feature every split uses. The blocks
for notebook 08 read the test set and the later observations, as notebook 08 does. They repeat its fits and
change no result.

Run it from the repository root, after `python src/data.py`:

    python src/split_counts.py

It takes about five minutes. It prints its results and saves nothing. It stops if the files in `data/raw/` do
not match the checksums of the study's snapshot. The later observations of notebook 08 are counted only if the
pull of 2026-12-06 is in `data/pulls/`.

How the repeated fits are checked: where a notebook prints scores for the forecasts, the script prints one of
them for the repeated forecasts (QLIKE in notebooks 06 and 08, RMSE in notebook 09) beside the notebook's
value, and `equal` when the two agree to four decimals, the precision of the notebooks. Equal scores are a
check on the fits, not a proof that every tree is the same. The fit of notebook 05 and the three walk-forwards
behind the combination weights have no printed score. For them the script prints the number of training rows
or origins, and the notebooks print the same numbers: 3,970 rows in notebook 05 (Part 5), and 3,335, 4,004 and
4,254 history origins, less the 9 left out for a missing feature, in notebook 06 (Part 2) and notebook 08
(Parts 2 and 9).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))   # so that `from src import ...` works, as in the notebooks

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

from src import data         # check_snapshot: the files in data/raw/ against their recorded checksums
from src import evaluation as ev
from src import features as ft
from src import models as md
from src import pipeline as pl
from src import secondary as sec
from src import walkforward as wf

COLUMN = "vix_minus_rv"      # the feature whose splits the decisions log reports
SERIES = ["spx", "vix", "vix3m", "vvix"]
PULL_DATE = "2026-12-06"     # the later pull of notebook 08
LATER_START = "2026-07-24"   # first origin of the later observations of notebook 08
NB09_PARAMS = dict(n_estimators=600, max_depth=1, learning_rate=0.03)   # the settings chosen in notebook 09, Part 3


# ------------------------------------------------------------------ the three boosting models


def qlike_model():
    """Boosting trained on QLIKE, built as in `pipeline.fit_boosting`."""
    return md.qlike_boosting(**pl.GB_PARAMS)


def squared_error_model():
    """Boosting trained on squared error, built as in `pipeline.fit_boosting_ls`."""
    return GradientBoostingRegressor(random_state=0, **pl.GB_LS_PARAMS)


def vix_level_model():
    """The boosting model of notebook 09, built as in `secondary.boosting_fit_predict`."""
    return GradientBoostingRegressor(random_state=0, **NB09_PARAMS)


# ------------------------------------------------------------------ counting


def split_counts(model, columns):
    """Number of splits on each feature, summed over all trees of one fitted model.

    The squared-error model keeps its trees in its public attribute `estimators_`. The QLIKE model has no
    public way to list its trees, so they are read from its private attribute `_predictors`
    (requirements.txt fixes the library version). A tree is stored as a table with one row per node. A node is
    a split or a leaf, and a split records the position of the feature it uses. `np.bincount` counts how often
    each position occurs, and `minlength` keeps a zero for a feature that has no split.
    """
    counts = np.zeros(len(columns), dtype=int)
    if hasattr(model, "regressor_"):                    # QLIKE model: a HistGradientBoostingRegressor in a wrapper
        for (tree,) in model.regressor_._predictors:    # each boosting round is a list that holds its one tree
            splits = tree.nodes[tree.nodes["is_leaf"] == 0]
            counts += np.bincount(splits["feature_idx"], minlength=len(columns))
    else:                                               # squared-error model: a GradientBoostingRegressor
        for tree in model.estimators_[:, 0]:            # one tree per boosting round
            feature = tree.tree_.feature                # one entry per node, negative for a leaf
            counts += np.bincount(feature[feature >= 0], minlength=len(columns))
    return pd.Series(counts, index=columns)


def walk_forward(label, make_model, X, y, origins, score=None, printed=None):
    """Repeat one walk-forward and print how its trees split.

    `score` and `printed` are the error measure and the value the notebook prints for these forecasts.
    """
    log = []                                            # the split counts of each refit

    def fit_predict(X_train, y_train, X_new):
        """One refit for `walkforward.supervised_walk_forward`: fit, record the splits, predict the new rows."""
        model = make_model().fit(X_train, y_train)
        log.append(split_counts(model, X_train.columns))
        return model.predict(X_new)

    forecasts = wf.supervised_walk_forward(fit_predict, X, y, origins)
    per_refit = pd.DataFrame(log)                       # one row per refit, one column per feature
    total = per_refit.sum()
    print(f"  {label}: {len(origins)} origins, {len(per_refit)} refits, {total.sum():,} splits, "
          f"{total[COLUMN]:,} on {COLUMN} (in {(per_refit[COLUMN] > 0).sum()} of {len(per_refit)} refits)")
    print(f"    splits per feature: {total.to_dict()}")
    if score is not None:
        value, notebook = f"{score(y.loc[origins], forecasts):.4f}", f"{printed:.4f}"
        verdict = "equal" if value == notebook else "NOT EQUAL"
        print(f"    {score.__name__.upper()} {value}, notebook {notebook}: {verdict}")   # the name is QLIKE or RMSE


# ------------------------------------------------------------------ data, as the notebooks build it


def load(folder):
    """The four series of one data folder, as a list in the order of SERIES (spx, vix, vix3m, vvix)."""
    return [pd.read_csv(folder / f"{name}.csv", index_col="Date", parse_dates=True)["Close"].rename(name)
            for name in SERIES]


def frames(spx, vix, vix3m, vvix):
    """Realized volatility, the 21-day-ahead target and the 13 boosting features."""
    ret = np.log(spx.dropna()).diff().dropna()
    rv = 100 * np.sqrt(252) * ret.rolling(21).std().dropna()
    return rv, ev.make_target(rv), ft.boosting_features(ret, rv, vix, vix3m, vvix)


def complete(X, dates):
    """The dates on which every feature has a value."""
    return dates[X.loc[dates].notna().all(axis=1).to_numpy()]


def history_before(X, rv, start):
    """The origins behind the combination weights: the dates from `pipeline.HISTORY_START` to the day before
    `start` on which every feature has a value."""
    dates = rv.index[(rv.index >= pd.Timestamp(pl.HISTORY_START)) & (rv.index < pd.Timestamp(start))]
    return complete(X, dates)


def notebook_08(label, series, start, printed):
    """Both boosting models on one sample of notebook 08, and the QLIKE model on the history before it.

    `printed` holds the QLIKE that notebook 08 prints for `boosting` and `boosting_ls` on this sample.
    """
    print(f"\nnotebook 08, {label}")
    rv, target, X = frames(*series)
    end = target.dropna().index[-1]                     # the last origin with a complete label
    origins = complete(X, rv.loc[start:end].index)
    walk_forward("boosting (QLIKE)", qlike_model, X, target, origins, ev.qlike, printed[0])
    walk_forward("boosting_ls (squared error)", squared_error_model, X, target, origins, ev.qlike, printed[1])
    walk_forward("boosting (QLIKE), history behind the combination weights", qlike_model, X, target,
                 history_before(X, rv, start))


# ------------------------------------------------------------------ the counts


def main():
    """Repeat the fits and print the counts, notebook by notebook."""
    if not data.check_snapshot():                       # prints one line per file
        sys.exit("data/raw/ does not hold the snapshot the analysis used, so the counts would not be the study's")
    print(f"scikit-learn {sklearn.__version__} (requirements.txt has the version the study used)")
    snapshot = load(ROOT / "data" / "raw")

    print("\nnotebook 05, the tuned QLIKE boosting model on the whole training set")
    rv, target, X = frames(*[s.loc[:ev.TRAIN_END] for s in snapshot])
    train = pd.concat([X, target.rename("target")], axis=1).dropna()
    counts = split_counts(qlike_model().fit(train[X.columns], train["target"]), X.columns)
    print(f"  {len(train)} training rows, {counts.sum()} splits, {counts[COLUMN]} on {COLUMN}")
    print(f"    splits per feature: {counts.to_dict()}")

    # The last argument of the first two calls is the QLIKE that notebook 06 prints in the table of its Part 3
    print("\nnotebook 06, evaluation set")
    evaluation = [s.loc[:ev.EVAL_LABEL_END] for s in snapshot]   # the data of notebook 06: no date of the test set
    rv, target, X = frames(*evaluation)
    origins = rv.loc[ev.EVAL_START:ev.EVAL_END].index            # each has every feature (asserted in notebook 06)
    walk_forward("boosting (QLIKE)", qlike_model, X, target, origins, ev.qlike, 0.2650)
    walk_forward("boosting_ls (squared error)", squared_error_model, X, target, origins, ev.qlike, 0.2700)
    walk_forward("boosting (QLIKE), history behind the combination weights", qlike_model, X, target,
                 history_before(X, rv, ev.EVAL_START))

    # Notebook 09 uses the data, features and origins of notebook 06, so it comes here.
    # The last argument is the RMSE that notebook 09 prints for its boosting model in Part 5
    print("\nnotebook 09, the VIX level 21 trading days ahead, evaluation set")
    vix_ahead = sec.vix_target(evaluation[1].reindex(rv.index))  # evaluation[1] is the VIX
    walk_forward("boosting (squared error)", vix_level_model, X, vix_ahead, origins, ev.rmse, 5.4582)

    # `printed` is the QLIKE of boosting and boosting_ls in notebook 08: Part 3 for the test set, Part 9 for
    # the later observations
    notebook_08("test set", snapshot, ev.TEST_START, printed=(0.1654, 0.1258))

    pull = ROOT / "data" / "pulls" / PULL_DATE
    if all((pull / f"{name}.csv").exists() for name in SERIES):
        pulled = [s.loc[s.index < pd.Timestamp(PULL_DATE)] for s in load(pull)]   # the pull day may be incomplete
        joined = [pl.splice(old, new) for old, new in zip(snapshot, pulled)]
        notebook_08("later observations", joined, LATER_START, printed=(0.4639, 0.5135))
    else:
        print(f"\nnotebook 08, later observations: not counted "
              f"(the four files of the pull are not all in data/pulls/{PULL_DATE})")


if __name__ == "__main__":
    main()
