"""Permutation test of the cross-validated R² of Ridge (RQ2; p. 40, Table 10).

For each section ratio score:
1. True R²: StandardScaler + RidgeCV on all filtered features, RepeatedKFold 5 x 3
   (the same splits as in 06_model_comparison.py).
2. The ratio scores are shuffled across articles N_PERMUTATIONS times and R² is recomputed
   with the same procedure, giving the null distribution.
3. p = (number of permuted R² >= true R² + 1) / (N_PERMUTATIONS + 1) (Ojala & Garriga, 2010).
4. Holm correction across the six sections.

Usage: python src/analysis/08_permutation_test.py
Outputs: results/permutation_test/permutation_test.csv, permutation_null_distributions.csv
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    FEATURES_FILTERED_CSV,
    PERMUTATION_TEST_DIR,
    PERMUTATION_TEST_CSV,
    PERMUTATION_NULL_CSV,
)

warnings.filterwarnings("ignore")

# Settings
TOOL_SUFFIXES = ["_TAALES", "_TAASSC", "_TAACO", "_TAALED", "_Readability", "_component_SEANCE"]
EXCLUDED_TARGETS = ["methods_non_questionnaire_ratio"]
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]

N_PERMUTATIONS = 1000
ALPHAS = np.logspace(-2, 4.5, 27)
OUTER_SPLITS, OUTER_REPEATS = 5, 3
RANDOM_STATE = 42


def holm(pvalues):
    """Holm-Bonferroni correction."""
    p = np.asarray(pvalues)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def main():
    PERMUTATION_TEST_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_FILTERED_CSV)
    features = [c for c in df.columns
                if any(c.endswith(s) for s in TOOL_SUFFIXES) and c not in LENGTH_DUPLICATES]
    targets = [c for c in df.columns if c.endswith("_ratio") and c not in EXCLUDED_TARGETS]

    model = Pipeline([("scaler", StandardScaler()), ("model", RidgeCV(alphas=ALPHAS))])
    cv = RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=RANDOM_STATE)

    rows, nulls = [], []
    for target in targets:
        t0 = time.time()
        mask = df[target].notna()
        X, y = df.loc[mask, features].values, df.loc[mask, target].values
        score, perm_scores, p = permutation_test_score(
            model, X, y, cv=cv, scoring="r2", n_permutations=N_PERMUTATIONS,
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        rows.append({
            "target": target, "n": int(mask.sum()), "r2": score,
            "null_mean": perm_scores.mean(), "null_sd": perm_scores.std(),
            "null_95th": np.percentile(perm_scores, 95), "null_max": perm_scores.max(),
            "n_null_ge_r2": int((perm_scores >= score).sum()), "p_value": p,
        })
        nulls.append(pd.DataFrame({"target": target, "r2_permuted": perm_scores}))
        print(f"{target}: R² = {score:.3f}, p = {p:.4f} [{time.time() - t0:.0f}s]")

    results = pd.DataFrame(rows)
    results["p_holm"] = holm(results["p_value"])
    results["significant"] = results["p_holm"] < 0.05
    results.round(4).to_csv(PERMUTATION_TEST_CSV, index=False)
    pd.concat(nulls).round(4).to_csv(PERMUTATION_NULL_CSV, index=False)
    print(f"Saved {PERMUTATION_TEST_DIR}")


if __name__ == "__main__":
    main()
