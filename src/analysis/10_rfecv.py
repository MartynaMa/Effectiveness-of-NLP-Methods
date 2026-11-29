"""Ridge regression with RFECV feature selection (Table 13).

Same outer folds (RepeatedKFold 5 x 3, seed 42), metrics and tuning as 06_model_comparison.py.
In each outer training fold: StandardScaler + RFECV (RidgeCV, step 10, inner RepeatedKFold 5 x 2)
gives an R² curve over the number of features, from which two subsets are taken: "max" (highest
mean inner R²) and "1se" (fewest features within one SE of the maximum). The models are then tuned
on the selected features (Ridge: RidgeCV; others: GridSearchCV 5-fold) and scored on the test fold.
RFECV on the full data gives the final feature sets and parameters. Grids are widened relative to
06_model_comparison.py because fewer features usually need weaker penalties (Ridge, ElasticNet)
and larger gamma (SVR). Results are merged into existing files, so models can be run separately.

Output: results/rfecv/rfecv_*.csv
Usage:  python src/analysis/10_rfecv.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import RFE, RFECV
from sklearn.linear_model import ElasticNet, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import FEATURES_FILTERED_CSV, RFECV_DIR

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Settings
TOOLS = {
    "TAALES": "_TAALES", "TAASSC": "_TAASSC", "TAACO": "_TAACO",
    "TAALED": "_TAALED", "Readability": "_Readability", "SEANCE": "_component_SEANCE",
}
EXCLUDED_TARGETS = ["methods_non_questionnaire_ratio"]
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]  # Word Count_TAALES is kept

MODELS_TO_RUN = ["Baseline", "Ridge"]  # any of make_models(); the thesis reports Ridge
VARIANTS = ["max", "1se"]

OUTER_SPLITS, OUTER_REPEATS = 5, 3   # outer CV: 15 folds
INNER_SPLITS = 5                     # inner CV for model tuning
RFE_SPLITS, RFE_REPEATS = 5, 2       # CV inside RFECV (number of features)
STEP = 10                            # features removed per RFE step
MIN_FEATURES = 1
RFE_ALPHAS = np.logspace(-2, 4.5, 27)  # RidgeCV alphas (0.01 ... ~31,600)
RANDOM_STATE = 42

RESULTS_CSV = RFECV_DIR / "rfecv_results.csv"
PIVOT_CSV = RFECV_DIR / "rfecv_pivot.csv"
FOLD_SCORES_CSV = RFECV_DIR / "rfecv_fold_scores.csv"
FINAL_PARAMS_CSV = RFECV_DIR / "rfecv_final_params.csv"
FINAL_FEATURES_CSV = RFECV_DIR / "rfecv_final_features.csv"
FREQUENCY_CSV = RFECV_DIR / "rfecv_feature_frequency.csv"
CURVES_CSV = RFECV_DIR / "rfecv_curves.csv"


def make_models():
    """Model -> (estimator, grid), as in 06_model_comparison.py with widened Ridge, ElasticNet, SVR grids."""
    svr = TransformedTargetRegressor(
        regressor=Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))]),
        transformer=StandardScaler(),  # standardised target: epsilon in SD units
    )
    return {
        "Baseline": (DummyRegressor(strategy="mean"), None),
        "Ridge": (
            Pipeline([("scaler", StandardScaler()), ("model", RidgeCV(alphas=RFE_ALPHAS))]),
            None,  # alpha tuned by RidgeCV (leave-one-out)
        ),
        "ElasticNet": (
            Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=20000))]),
            {
                "model__alpha": np.round(np.logspace(-4, 0.5, 19), 5),  # 0.0001 ... ~3.2
                "model__l1_ratio": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5],
            },
        ),
        "SVR": (
            svr,
            {
                "regressor__svr__C": [0.3, 1, 3, 10, 30, 100],
                "regressor__svr__gamma": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3],
                "regressor__svr__epsilon": [0.1, 0.3, 0.5],
            },
        ),
        "RandomForest": (
            RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
            {
                "max_depth": [3, 6, None],
                "min_samples_leaf": [1, 2, 5, 10],
                "max_features": ["sqrt", 0.3],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(subsample=0.8, max_features="sqrt", random_state=RANDOM_STATE),
            {
                "n_estimators": [200, 500],
                "learning_rate": [0.01, 0.03],
                "max_depth": [2, 3, 4],
                "min_samples_leaf": [5, 10],
            },
        ),
    }


def n_used_features(estimator, n_total):
    """Number of non-zero ElasticNet coefficients; all features for other models."""
    est = estimator.best_estimator_ if hasattr(estimator, "best_estimator_") else estimator
    if isinstance(est, Pipeline) and isinstance(est.named_steps.get("model"), ElasticNet):
        return int(np.sum(est.named_steps["model"].coef_ != 0))
    return n_total


def short(name):
    return name.split("__")[-1]


def plain(v):
    return v.item() if hasattr(v, "item") else v


NATURAL_BOUNDS = {"min_samples_leaf": 1}


def edge_params(best_params, grid):
    """Parameters whose selected value lies at the edge of a numeric grid (None = unbounded)."""
    edges = []
    for p, value in best_params.items():
        options = [v for v in grid[p] if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(options) < 2 or not isinstance(value, (int, float)):
            continue
        at_low = value == min(options) and NATURAL_BOUNDS.get(short(p)) != value
        at_high = value == max(options) and None not in list(grid[p])
        if at_low or at_high:
            edges.append(f"{short(p)}={plain(value)}")
    return "; ".join(edges)


def save_merged(new_rows, path, keys):
    """Append rows to a CSV, replacing earlier rows with the same keys."""
    new = pd.DataFrame(new_rows)
    if path.exists():
        old = pd.read_csv(path)
        done = set(map(tuple, new[list(keys)].drop_duplicates().values))
        old = old[[tuple(r) not in done for r in old[list(keys)].values]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def tool_of(feature):
    for tool, suffix in TOOLS.items():
        if feature.endswith(suffix):
            return tool
    return "?"


def rfe_sizes(n_total, step, k_min):
    """Feature counts evaluated by RFECV: from n_total down by `step`, then k_min.
    E.g. 33 features, step 10, minimum 1 -> [1, 3, 13, 23, 33]."""
    sizes, k = [], n_total
    while k > k_min:
        sizes.append(k)
        k = max(k - step, k_min)
    sizes.append(k_min)
    return np.array(sorted(set(sizes)))


def select_features(X_tr, y_tr):
    """RFECV on the training part -> feature masks {"max", "1se"} and the R² curve."""
    Xs = StandardScaler().fit_transform(X_tr)  # RFE ranks features by |coefficient|
    rfe_cv = RepeatedKFold(n_splits=RFE_SPLITS, n_repeats=RFE_REPEATS, random_state=RANDOM_STATE)
    rfecv = RFECV(RidgeCV(alphas=RFE_ALPHAS), step=STEP, min_features_to_select=MIN_FEATURES,
                  cv=rfe_cv, scoring="r2", n_jobs=1).fit(Xs, y_tr)

    res = rfecv.cv_results_
    mean = np.asarray(res["mean_test_score"])
    sd = np.asarray(res["std_test_score"])
    # scikit-learn >= 1.5 stores the evaluated feature counts; older versions: recompute
    n_feat = (np.asarray(res["n_features"]) if "n_features" in res
              else rfe_sizes(X_tr.shape[1], STEP, MIN_FEATURES))
    if len(n_feat) != len(mean):
        raise ValueError(f"RFECV curve length mismatch: {len(n_feat)} sizes, {len(mean)} scores")

    # one-SE rule: fewest features with R² >= max - SE(max)
    se = sd / np.sqrt(RFE_SPLITS * RFE_REPEATS)
    best = np.argmax(mean)
    k_1se = int(n_feat[mean >= mean[best] - se[best]].min())

    support_max = rfecv.support_
    if k_1se == rfecv.n_features_:
        support_1se = support_max
    else:
        # same elimination path as RFECV (same estimator and step), stopped at k_1se
        support_1se = RFE(RidgeCV(alphas=RFE_ALPHAS), n_features_to_select=k_1se,
                          step=STEP).fit(Xs, y_tr).support_

    curve = pd.DataFrame({"n_features": n_feat, "inner_r2_mean": mean, "inner_r2_sd": sd})
    return {"max": support_max, "1se": support_1se}, curve


def analyse_target(df, features, target, models):
    mask = df[target].notna()
    X, y = df.loc[mask, features].values, df.loc[mask, target].values
    names = np.array(features)
    outer = RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=RANDOM_STATE)
    inner = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(outer.split(X))
    print(target)

    # 1) feature selection in the 15 outer folds and on the full data (parallel)
    jobs = [(X[tr], y[tr]) for tr, _ in splits] + [(X, y)]
    selections = Parallel(n_jobs=-1)(delayed(select_features)(Xt, yt) for Xt, yt in jobs)
    fold_sel, (final_sel, _) = selections[:-1], selections[-1]

    # selection frequency, curves, final feature sets
    freq = []
    for v in VARIANTS:
        counts = pd.Series(np.concatenate([names[s[v]] for s, _ in fold_sel])).value_counts()
        for f, c in counts.items():
            freq.append({"target": target, "variant": v, "feature": f, "tool": tool_of(f),
                         "n_folds_selected": int(c), "proportion": round(c / len(splits), 3),
                         "in_final": bool(final_sel[v][features.index(f)])})
    curves = (pd.concat([c for _, c in fold_sel])
              .groupby("n_features", as_index=False)[["inner_r2_mean", "inner_r2_sd"]].mean()
              .assign(target=target))
    final_features = [{"target": target, "variant": v, "n_selected": int(final_sel[v].sum()),
                       "features": "; ".join(names[final_sel[v]])} for v in VARIANTS]
    save_merged(freq, FREQUENCY_CSV, keys=("target",))
    save_merged(curves.round(4).to_dict("records"), CURVES_CSV, keys=("target",))
    save_merged(final_features, FINAL_FEATURES_CSV, keys=("target",))

    # 2) models on the selected features
    results, fold_scores, final_params = [], [], []
    for name, (model, grid) in models.items():
        for v in VARIANTS:
            r2s, rmses, maes, n_sel, n_used = [], [], [], [], []
            for fold, ((tr, te), (sel, _)) in enumerate(zip(splits, fold_sel), start=1):
                cols = sel[v]
                est = clone(model) if grid is None else GridSearchCV(
                    clone(model), grid, cv=inner, scoring="r2", n_jobs=-1)
                est.fit(X[tr][:, cols], y[tr])
                pred = est.predict(X[te][:, cols])
                r2s.append(r2_score(y[te], pred))
                rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
                maes.append(mean_absolute_error(y[te], pred))
                n_sel.append(int(cols.sum()))
                n_used.append(n_used_features(est, int(cols.sum())))
                fold_scores.append({"target": target, "variant": v, "model": name, "fold": fold,
                                    "n_selected": int(cols.sum()), "r2": r2s[-1]})
            r2s = np.array(r2s)
            results.append({
                "target": target, "variant": v, "model": name, "n_samples": int(mask.sum()),
                "r2_mean": r2s.mean(), "r2_sd": r2s.std(),
                "rmse_mean": np.mean(rmses), "rmse_sd": np.std(rmses),
                "mae_mean": np.mean(maes), "mae_sd": np.std(maes),
                "n_selected_mean": np.mean(n_sel), "n_features_mean": np.mean(n_used),
                "folds_r2_positive": int((r2s > 0).sum()),
            })

            # final parameters: GridSearchCV on the full data and final features
            edge = ""
            if grid is not None:
                cols = final_sel[v]
                final = GridSearchCV(clone(model), grid, cv=inner, scoring="r2", n_jobs=-1).fit(X[:, cols], y)
                edge = edge_params(final.best_params_, grid)
                final_params.append({
                    "target": target, "variant": v, "model": name, "n_selected": int(cols.sum()),
                    "params": {short(k): plain(p) for k, p in final.best_params_.items()},
                    "inner_cv_r2": round(final.best_score_, 4), "edge_params": edge,
                })

            if edge:
                print(f"Warning: {target} {name} {v}: parameter at grid edge ({edge})")

    keys = ("target", "variant", "model")
    full = save_merged(results, RESULTS_CSV, keys=keys)
    save_merged(fold_scores, FOLD_SCORES_CSV, keys=keys)
    if final_params:
        save_merged(final_params, FINAL_PARAMS_CSV, keys=keys)
    return full


def main():
    RFECV_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_FILTERED_CSV)

    features = [c for c in df.columns
                if any(c.endswith(s) for s in TOOLS.values()) and c not in LENGTH_DUPLICATES]
    targets = [c for c in df.columns if c.endswith("_ratio") and c not in EXCLUDED_TARGETS]
    models = {m: spec for m, spec in make_models().items() if m in MODELS_TO_RUN}

    for target in targets:
        full = analyse_target(df, features, target, models)  # saved after each section

    pivot = full.pivot_table(index=["variant", "model"], columns="target", values="r2_mean")
    pivot["mean_r2"] = pivot.mean(axis=1)
    pivot = pivot.sort_values("mean_r2", ascending=False).round(3)
    pivot.to_csv(PIVOT_CSV)
    print(f"Saved {RFECV_DIR}")


if __name__ == "__main__":
    main()