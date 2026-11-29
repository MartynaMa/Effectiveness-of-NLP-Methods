"""Comparison of regression models with nested cross-validation (RQ2; Tables 9, 10 and D1).

Models: Ridge, ElasticNet, SVR (RBF), Random Forest, Gradient Boosting and a mean baseline
(DummyRegressor), trained on all filtered features to predict each section ratio score.

- Outer loop: RepeatedKFold 5 x 3 (15 folds); the same splits are used for every model.
- Inner loop: Ridge tunes alpha with RidgeCV (efficient leave-one-out), as in all later analyses;
  the other models use GridSearchCV with an inner 5-fold CV (grids in Table 2).
- Hyperparameters chosen in each outer fold -> tuning_fold_params.csv (Table D1).
- GridSearchCV on the full data gives descriptive final parameters only; values at the edge of
  a grid are flagged in `edge_params`.

Results are merged into the existing files (rows for the same model and section are replaced),
so models can be run separately:
    python src/analysis/06_model_comparison.py [--models Ridge ElasticNet ...]
Outputs: results/model_comparison/tuning_*.csv
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    FEATURES_FILTERED_CSV,
    MODEL_COMPARISON_DIR,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_PIVOT_CSV,
    MODEL_COMPARISON_FINAL_PARAMS_CSV,
    MODEL_COMPARISON_FOLD_SCORES_CSV,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Settings
TOOL_SUFFIXES = ["_TAALES", "_TAASSC", "_TAACO", "_TAALED", "_Readability", "_component_SEANCE"]
EXCLUDED_TARGETS = ["methods_non_questionnaire_ratio"]
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]  # Word Count_TAALES is kept

ALL_MODELS = ["Baseline", "Ridge", "ElasticNet", "SVR", "RandomForest", "GradientBoosting"]
MODELS_TO_RUN = ["Ridge"]

RIDGE_ALPHAS = np.logspace(-2, 4.5, 27)  # same grid as in 08_permutation_test.py and later analyses
OUTER_SPLITS, OUTER_REPEATS = 5, 3
INNER_SPLITS = 5
RANDOM_STATE = 42
FOLD_PARAMS_CSV = MODEL_COMPARISON_DIR / "tuning_fold_params.csv"


def make_models():
    """Model name -> (estimator, grid). grid = None: no GridSearchCV (Baseline; Ridge uses RidgeCV)."""
    svr = TransformedTargetRegressor(
        regressor=Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))]),
        transformer=StandardScaler(),  # standardised target, so epsilon is in SD units
    )
    return {
        "Baseline": (DummyRegressor(strategy="mean"), None),
        "Ridge": (
            Pipeline([("scaler", StandardScaler()), ("model", RidgeCV(alphas=RIDGE_ALPHAS))]),
            None,
        ),
        "ElasticNet": (
            Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=20000))]),
            {
                "model__alpha": np.round(np.logspace(-2, 0.5, 11), 4),
                "model__l1_ratio": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5],
            },
        ),
        "SVR": (
            svr,
            {
                  "regressor__svr__C": [0.1, 0.3, 1, 3, 10, 30, 100],
                  "regressor__svr__gamma": [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
                  "regressor__svr__epsilon": [0.1, 0.3, 0.5],
            },
        ),
        "RandomForest": (
            RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
            {
                "max_depth": [3, 6, 10, 20, None],
                "min_samples_leaf": [1, 2, 5, 10],
                "max_features": ["sqrt", 0.3, "log2", None],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(subsample=0.8, max_features="sqrt", random_state=RANDOM_STATE),
            {
                "n_estimators": [200, 500, 1000],
                "learning_rate": [0.005, 0.01, 0.03],
                "max_depth": [3, 4, 6],
                "min_samples_leaf": [5, 10, 20],
            },
        ),
    }


def n_used_features(estimator, n_total):
    """Number of non-zero ElasticNet coefficients; all features for the other models."""
    est = estimator.best_estimator_ if hasattr(estimator, "best_estimator_") else estimator
    if isinstance(est, Pipeline) and isinstance(est.named_steps.get("model"), ElasticNet):
        return int(np.sum(est.named_steps["model"].coef_ != 0))
    return n_total


def short(name):
    return name.split("__")[-1]


def plain(v):
    return v.item() if hasattr(v, "item") else v


def chosen_params(estimator):
    """Hyperparameters chosen in a fold: best_params_ of GridSearchCV or alpha_ of RidgeCV."""
    if hasattr(estimator, "best_params_"):
        return {short(k): plain(v) for k, v in estimator.best_params_.items()}
    if isinstance(estimator, Pipeline) and isinstance(estimator.named_steps.get("model"), RidgeCV):
        return {"alpha": plain(estimator.named_steps["model"].alpha_)}
    return None


# Natural lower bounds are not flagged as grid edges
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


def save_merged(new_rows, path, keys=("target", "model")):
    """Append results to a file, replacing earlier rows with the same (target, model)."""
    new = pd.DataFrame(new_rows)
    if path.exists():
        old = pd.read_csv(path)
        done = set(map(tuple, new[list(keys)].drop_duplicates().values))
        old = old[[tuple(r) not in done for r in old[list(keys)].values]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def main():
    parser = argparse.ArgumentParser(description="Nested-CV comparison of regression models.")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=MODELS_TO_RUN,
                        help=f"models to (re)run; default: {' '.join(MODELS_TO_RUN)}")
    models_to_run = parser.parse_args().models

    MODEL_COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_FILTERED_CSV)

    features = [c for c in df.columns
                if any(c.endswith(s) for s in TOOL_SUFFIXES) and c not in LENGTH_DUPLICATES]
    targets = [c for c in df.columns if c.endswith("_ratio") and c not in EXCLUDED_TARGETS]
    models = {m: spec for m, spec in make_models().items() if m in models_to_run}

    outer = RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=RANDOM_STATE)
    inner = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}

    for target in targets:
        mask = df[target].notna()
        X, y = df.loc[mask, features].values, df.loc[mask, target].values

        results, fold_scores, final_params, fold_params = [], [], [], []
        for name, (model, grid) in models.items():
            t0 = time.time()
            est = model if grid is None else GridSearchCV(model, grid, cv=inner, scoring="r2", n_jobs=-1)

            # Nested CV: model evaluation
            cv = cross_validate(est, X, y, cv=outer, scoring=scoring, return_estimator=True)
            for fold, e in enumerate(cv["estimator"], start=1):
                params = chosen_params(e)
                if params is not None:
                    fold_params.append({"target": target, "model": name, "fold": fold, **params})
            n_feat = [n_used_features(e, len(features)) for e in cv["estimator"]]
            results.append({
                "target": target, "model": name, "n_samples": int(mask.sum()),
                "r2_mean": cv["test_r2"].mean(), "r2_sd": cv["test_r2"].std(),
                "rmse_mean": -cv["test_rmse"].mean(), "rmse_sd": cv["test_rmse"].std(),
                "mae_mean": -cv["test_mae"].mean(), "mae_sd": cv["test_mae"].std(),
                "n_features_mean": np.mean(n_feat),
            })
            for fold, r2 in enumerate(cv["test_r2"], start=1):
                fold_scores.append({"target": target, "model": name, "fold": fold, "r2": r2})

            # Tuning on the full data: descriptive final parameters
            edge = ""
            if grid is not None:
                final = GridSearchCV(model, grid, cv=inner, scoring="r2", n_jobs=-1).fit(X, y)
                edge = edge_params(final.best_params_, grid)
                final_params.append({
                    "target": target, "model": name,
                    "params": {short(k): plain(v) for k, v in final.best_params_.items()},
                    "inner_cv_r2": round(final.best_score_, 4),
                    "edge_params": edge,
                })
            elif name == "Ridge":
                alphas = [p["alpha"] for p in fold_params if p["model"] == "Ridge"]
                at_edge = [a for a in alphas if a in (RIDGE_ALPHAS.min(), RIDGE_ALPHAS.max())]
                edge = f"alpha at grid edge in {len(at_edge)}/{len(alphas)} folds" if at_edge else ""

            r = results[-1]
            print(f"{target} | {name}: R² = {r['r2_mean']:.3f} [{time.time() - t0:.0f}s]"
                  + (f"  warning: {edge}" if edge else ""))

        # Save after each section so that results survive an interruption
        full = save_merged(results, MODEL_COMPARISON_CSV)
        save_merged(fold_scores, MODEL_COMPARISON_FOLD_SCORES_CSV)
        if final_params:
            save_merged(final_params, MODEL_COMPARISON_FINAL_PARAMS_CSV)
        if fold_params:
            save_merged(fold_params, FOLD_PARAMS_CSV)

    pivot = full.pivot(index="model", columns="target", values="r2_mean")
    pivot["mean_r2"] = pivot.mean(axis=1)
    pivot = pivot.sort_values("mean_r2", ascending=False).round(3)
    pivot.to_csv(MODEL_COMPARISON_PIVOT_CSV)
    print(f"Saved {MODEL_COMPARISON_DIR}")


if __name__ == "__main__":
    main()
