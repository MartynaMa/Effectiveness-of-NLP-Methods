"""Predictive performance of individual NLP tools and their combinations (RQ3; Tables 11 and 12).

For each section ratio score: StandardScaler + RidgeCV, RepeatedKFold 5 x 3 (the same splits as in
06_model_comparison.py and 08_permutation_test.py).
1. All 63 combinations of the six tools -> mean and SD of R² over 15 folds. From these:
   each tool alone, all tools without a given tool and its unique contribution (computed per fold,
   with SE and the number of folds with a positive contribution), and the best combination for
   each number of tools (descriptive, selected on the same data, so slightly optimistic).
2. Permutation test for each tool alone (N_PERMUTATIONS permutations). Main correction: Holm over
   all 36 tests (p_holm_all, significant); p_holm_section is Holm within a section, for comparison.

Usage: python src/analysis/09_tools_regression.py
Outputs: results/tools_regression/tools_single.csv, tools_combinations.csv, tools_best_by_size.csv
"""
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_val_score, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    FEATURES_FILTERED_CSV,
    TOOLS_REGRESSION_DIR,
    TOOLS_REGRESSION_SINGLE_CSV,
    TOOLS_REGRESSION_COMBOS_CSV,
    TOOLS_REGRESSION_BEST_BY_SIZE_CSV,
)

warnings.filterwarnings("ignore")

# Settings
TOOLS = {
    "TAALES": "_TAALES", "TAASSC": "_TAASSC", "TAACO": "_TAACO",
    "TAALED": "_TAALED", "Readability": "_Readability", "SEANCE": "_component_SEANCE",
}
EXCLUDED_TARGETS = ["methods_non_questionnaire_ratio"]
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]

RUN_PERMUTATION_TEST = True
N_PERMUTATIONS = 1000
ALPHAS = np.logspace(-2, 4.5, 27)
OUTER_SPLITS, OUTER_REPEATS = 5, 3
RANDOM_STATE = 42


def model():
    return Pipeline([("scaler", StandardScaler()), ("model", RidgeCV(alphas=ALPHAS))])


def cv():
    return RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=RANDOM_STATE)


def holm(pvalues):
    """Holm-Bonferroni correction."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def combo_r2(X_df, y, cols):
    """R² in each of the 15 folds."""
    return cross_val_score(model(), X_df[cols].values, y, cv=cv(), scoring="r2")


def analyse_target(df, tool_cols, target):
    mask = df[target].notna()
    y = df.loc[mask, target].values
    X_df = df.loc[mask, [c for cols in tool_cols.values() for c in cols]]
    names = list(tool_cols)

    # All combinations of tools
    combos = [c for size in range(1, len(names) + 1) for c in combinations(names, size)]
    scores = Parallel(n_jobs=-1)(
        delayed(combo_r2)(X_df, y, [f for t in c for f in tool_cols[t]]) for c in combos)
    folds = dict(zip(combos, scores))
    combos_df = pd.DataFrame([
        {"target": target, "n_tools": len(c), "tools": " + ".join(c),
         "n_features": sum(len(tool_cols[t]) for t in c),
         "r2_mean": folds[c].mean(), "r2_sd": folds[c].std()}
        for c in combos
    ])
    all_key = tuple(names)

    # Single tools: alone, without the tool, permutation test
    rows = []
    for t in names:
        without = tuple(n for n in names if n != t)
        unique = folds[all_key] - folds[without]  # unique contribution per fold (same folds)
        row = {"target": target, "tool": t, "n_features": len(tool_cols[t]),
               "r2_alone": folds[(t,)].mean(), "r2_alone_sd": folds[(t,)].std(),
               "r2_all": folds[all_key].mean(), "r2_without": folds[without].mean(),
               "unique_r2": unique.mean(), "unique_r2_se": unique.std() / np.sqrt(len(unique)),
               "unique_folds_positive": f"{(unique > 0).sum()}/{len(unique)}"}
        if RUN_PERMUTATION_TEST:
            _, perm, p = permutation_test_score(
                model(), X_df[tool_cols[t]].values, y, cv=cv(), scoring="r2",
                n_permutations=N_PERMUTATIONS, random_state=RANDOM_STATE, n_jobs=-1)
            row.update({"null_mean": perm.mean(), "null_95th": np.percentile(perm, 95), "p_value": p})
        rows.append(row)
    single = pd.DataFrame(rows)
    if RUN_PERMUTATION_TEST:
        single["p_holm_section"] = holm(single["p_value"])
    return single.sort_values("r2_alone", ascending=False), combos_df


def main():
    TOOLS_REGRESSION_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_FILTERED_CSV)
    features = [c for c in df.columns
                if any(c.endswith(s) for s in TOOLS.values()) and c not in LENGTH_DUPLICATES]
    tool_cols = {t: [f for f in features if f.endswith(suf)] for t, suf in TOOLS.items()}
    targets = [c for c in df.columns if c.endswith("_ratio") and c not in EXCLUDED_TARGETS]

    singles, combos = [], []
    for target in targets:
        t0 = time.time()
        s, c = analyse_target(df, tool_cols, target)
        singles.append(s)
        combos.append(c)
        # Save after each section so that results survive an interruption
        pd.concat(singles, ignore_index=True).round(4).to_csv(TOOLS_REGRESSION_SINGLE_CSV, index=False)
        pd.concat(combos, ignore_index=True).round(4).to_csv(TOOLS_REGRESSION_COMBOS_CSV, index=False)
        print(f"{target} [{time.time() - t0:.0f}s]")

    # ignore_index=True: each section has rows 0-62; without it idxmax/.loc would mix sections
    singles = pd.concat(singles, ignore_index=True)
    if RUN_PERMUTATION_TEST:
        singles["p_holm_all"] = holm(singles["p_value"])
        singles["significant"] = singles["p_holm_all"] < 0.05
    singles = singles.round(4)
    singles.to_csv(TOOLS_REGRESSION_SINGLE_CSV, index=False)
    combos = pd.concat(combos, ignore_index=True).round(4)
    best = combos.loc[combos.groupby(["target", "n_tools"])["r2_mean"].idxmax()]
    best.to_csv(TOOLS_REGRESSION_BEST_BY_SIZE_CSV, index=False)
    print(f"Saved {TOOLS_REGRESSION_DIR}")


if __name__ == "__main__":
    main()
