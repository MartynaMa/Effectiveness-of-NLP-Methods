"""Shapley decomposition of cross-validated R² among individual features (Table 16, Appendix E Table E1).

For each section, the K features most strongly correlated with the ratio score (|Spearman rho|,
full data) are decomposed: K = 30 (main, 1,000 random orders) and K = 20 / 40 (robustness, 500
orders). Values come from shapley_utils.SubsetValue (Ridge, alpha tuned per subset and fold, the
common 15 folds) and sum to R²(K features) - R²(training mean). Because features are selected on
the full data, this is a descriptive analysis, not an estimate of predictive accuracy.
Per feature the script also reports R² alone, unique R², Spearman rho, the most similar feature,
its |rho| >= .7 group and the features it represents after filtering.

Input:  results/feature_filtering/features_filtered.csv, kept_with_dropped.csv
Output: results/shapley_decomposition/decomposition_features.csv,
        decomposition_feature_groups.csv, decomposition_features_summary.csv
Usage:  python src/analysis/13_shapley_features.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES_FILTERED_CSV, SHAPLEY_DIR, KEPT_WITH_DROPPED_CSV
from shapley_utils import (SubsetValue, feature_columns, shapley, similarity_info, spearman,
                           tool_of)

# Settings
TARGETS = ["methods_general_ratio", "results_ratio", "transparency_ratio",
           "conclusions_ratio", "methods_questionnaire_ratio"]
K_MAIN = 30
K_ROBUSTNESS = [20, 40]
N_PERMUTATIONS = {30: 1000, 20: 500, 40: 500}
TOP_COMPARE = 10  # robustness: overlap of the top features with K = 30

FEATURES_CSV = SHAPLEY_DIR / "decomposition_features.csv"
GROUPS_CSV = SHAPLEY_DIR / "decomposition_feature_groups.csv"
SUMMARY_CSV = SHAPLEY_DIR / "decomposition_features_summary.csv"


def decompose(X_all, y, names_all, rho_all, k, n_perm, target):
    idx = np.argsort(-np.abs(rho_all))[:k]
    X, names = X_all[:, idx], np.array(names_all)[idx]
    value = SubsetValue(X, y)
    phi, se, exact = shapley(value, k, n_perm)
    full, base = value(range(k)), value.baseline
    sim = similarity_info(X, names)
    res = pd.DataFrame({
        "target": target, "k": k, "feature": names, "tool": [tool_of(f) for f in names],
        "shapley_r2": phi, "shapley_se": se, "share_pct": 100 * phi / (full - base),
        "r2_alone": [value([j]) for j in range(k)],
        "unique_r2": [full - value([i for i in range(k) if i != j]) for j in range(k)],
        "spearman_rho": rho_all[idx], "direction": np.where(rho_all[idx] > 0, "↑", "↓"),
        **sim,
    })
    res["rank"] = res["shapley_r2"].rank(ascending=False).astype(int)
    return res.sort_values("rank"), full, base


def group_table(res):
    g = res.dropna(subset=["group_07"]).groupby("group_07")
    out = g.agg(n_features=("feature", "size"), features=("feature", "; ".join),
                sum_shapley_r2=("shapley_r2", "sum"), mean_shapley_r2=("shapley_r2", "mean"),
                sum_share_pct=("share_pct", "sum")).reset_index()
    out.insert(0, "target", res["target"].iloc[0])
    return out.sort_values("sum_shapley_r2", ascending=False)


def main():
    SHAPLEY_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_FILTERED_CSV)
    features = feature_columns(df)
    kwd = pd.read_csv(KEPT_WITH_DROPPED_CSV)[["kept_feature", "dropped_features"]].rename(
        columns={"kept_feature": "feature", "dropped_features": "represents"})

    results, groups, summary = [], [], []
    for target in TARGETS:
        print(target)
        mask = df[target].notna()
        X, y = df.loc[mask, features].values, df.loc[mask, target].values
        rho = spearman(X, y)
        r2_full_model = SubsetValue(X, y)(range(X.shape[1]))  # all features, same method
        top_main = None
        for k in [K_MAIN] + K_ROBUSTNESS:
            res, full, base = decompose(X, y, features, rho, k, N_PERMUTATIONS[k], target)
            results.append(res)
            if k == K_MAIN:
                groups.append(group_table(res))
                top_main = list(res["feature"].head(TOP_COMPARE))
            common = len(set(top_main) & set(res["feature"].head(TOP_COMPARE)))
            summary.append({"target": target, "k": k, "r2_k_features": full, "r2_baseline": base,
                            "r2_all_features": r2_full_model, "coverage_pct": 100 * full / r2_full_model,
                            f"top{TOP_COMPARE}_common_with_k{K_MAIN}": common})

    res = pd.concat(results, ignore_index=True).merge(kwd, on="feature", how="left")
    res.round(4).to_csv(FEATURES_CSV, index=False)
    pd.concat(groups, ignore_index=True).round(4).to_csv(GROUPS_CSV, index=False)
    summ = pd.DataFrame(summary)
    summ.round(4).to_csv(SUMMARY_CSV, index=False)
    print(f"Saved {FEATURES_CSV.parent}")


if __name__ == "__main__":
    main()
