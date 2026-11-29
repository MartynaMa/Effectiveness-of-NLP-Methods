"""Summary of the nested cross-validation model comparison (Tables 9 and 10, Appendix Table D1).

Reads the output of 06_model_comparison.py and writes to results/model_comparison/:
1. model_mean_r2.csv: mean R² of each model across sections.
2. ridge_summary.csv: Ridge per section (Table 10): R², RMSE and MAE (mean and SD over folds),
   RMSE and MAE reduction relative to the baseline (%), folds in which Ridge beats the baseline.
3. model_vs_ridge.csv: each model vs Ridge per section, paired over the same 15 folds: mean R²
   difference, folds in which the model was better, corrected resampled t-test (Nadeau & Bengio, 2003;
   Bouckaert & Frank, 2004) and Holm-adjusted p over all comparisons. Training sets overlap across
   folds, so the variance of the differences is scaled by (1/J + n_test/n_train) instead of 1/J.
4. fold_params_summary.csv: hyperparameter values selected in the outer folds (Appendix Table D1),
   if tuning_fold_params.csv exists.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import MODEL_COMPARISON_DIR, MODEL_COMPARISON_CSV, MODEL_COMPARISON_FOLD_SCORES_CSV

REFERENCE = "Ridge"
BASELINE = "Baseline"
OUTER_SPLITS = 5  # as in 06_model_comparison.py; n_test / n_train = 1 / (OUTER_SPLITS - 1)
FOLD_PARAMS_CSV = MODEL_COMPARISON_DIR / "tuning_fold_params.csv"
MODEL_PARAMS = {  # parameters tuned in 06_model_comparison.py (empty CSV cell = None, e.g. max_depth=None)
    "Ridge": ["alpha"],
    "ElasticNet": ["alpha", "l1_ratio"],
    "SVR": ["C", "gamma", "epsilon"],
    "RandomForest": ["max_depth", "min_samples_leaf", "max_features"],
    "GradientBoosting": ["n_estimators", "learning_rate", "max_depth", "min_samples_leaf"],
}


def holm(pvalues):
    """Holm-Bonferroni adjustment."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def corrected_ttest(diff, test_train_ratio):
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for differences from J folds of repeated CV."""
    J = len(diff)
    se = np.sqrt((1 / J + test_train_ratio) * np.var(diff, ddof=1))
    t = diff.mean() / se
    return t, 2 * stats.t.sf(abs(t), J - 1)


def fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def main():
    res = pd.read_csv(MODEL_COMPARISON_CSV)
    folds = pd.read_csv(MODEL_COMPARISON_FOLD_SCORES_CSV)
    wide = folds.pivot_table(index=["target", "fold"], columns="model", values="r2")
    n_folds = wide.groupby(level="target").size()

    mean_r2 = res.groupby("model")["r2_mean"].mean().sort_values(ascending=False).rename("mean_r2")
    mean_r2.round(4).to_csv(MODEL_COMPARISON_DIR / "model_mean_r2.csv")

    ridge = res[res["model"] == REFERENCE].set_index("target")
    base = res[res["model"] == BASELINE].set_index("target")
    above = (wide[REFERENCE] > wide[BASELINE]).groupby(level="target").sum()
    ridge_summary = pd.DataFrame({
        "n_samples": ridge["n_samples"],
        "r2_mean": ridge["r2_mean"], "r2_sd": ridge["r2_sd"],
        "rmse_mean": ridge["rmse_mean"], "rmse_sd": ridge["rmse_sd"],
        "mae_mean": ridge["mae_mean"], "mae_sd": ridge["mae_sd"],
        "rmse_reduction_pct": 100 * (1 - ridge["rmse_mean"] / base["rmse_mean"]),
        "mae_reduction_pct": 100 * (1 - ridge["mae_mean"] / base["mae_mean"]),
        "folds_above_baseline": above.astype(int).astype(str) + "/" + n_folds.astype(str),
    }).sort_values("r2_mean", ascending=False)
    ridge_summary.round(4).to_csv(MODEL_COMPARISON_DIR / "ridge_summary.csv")

    ratio = 1 / (OUTER_SPLITS - 1)
    rows = []
    for target, d in wide.groupby(level="target"):
        for model in [m for m in d.columns if m not in (REFERENCE, BASELINE)]:
            diff = (d[model] - d[REFERENCE]).dropna().values
            t, p = corrected_ttest(diff, ratio)
            rows.append({"target": target, "model": model, "r2_diff_mean": diff.mean(),
                         "folds_better": f"{(diff > 0).sum()}/{len(diff)}",
                         "t": t, "df": len(diff) - 1, "p": p})
    comp = pd.DataFrame(rows)
    comp["p_holm"] = holm(comp["p"])
    comp.round(4).to_csv(MODEL_COMPARISON_DIR / "model_vs_ridge.csv", index=False)

    if FOLD_PARAMS_CSV.exists():
        fp = pd.read_csv(FOLD_PARAMS_CSV)
        rows = []
        for (target, model), d in fp.groupby(["target", "model"]):
            for param in MODEL_PARAMS.get(model, []):
                values = d[param].astype(object).where(d[param].notna(), "None")
                counts = values.map(fmt).value_counts()
                row = {"target": target, "model": model, "param": param,
                       "values_n_folds": "; ".join(f"{v} ({n})" for v, n in counts.items())}
                num = pd.to_numeric(values, errors="coerce")
                if num.notna().all():
                    row.update({"median": num.median(), "min": num.min(), "max": num.max()})
                rows.append(row)
        pd.DataFrame(rows).to_csv(MODEL_COMPARISON_DIR / "fold_params_summary.csv", index=False)
    else:
        print(f"Warning: {FOLD_PARAMS_CSV.name} not found, skipping the fold hyperparameter summary.")

    print(f"Saved results to {MODEL_COMPARISON_DIR}")


if __name__ == "__main__":
    main()