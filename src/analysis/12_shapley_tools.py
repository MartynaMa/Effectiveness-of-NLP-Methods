"""Shapley decomposition of cross-validated R² among the six NLP tools (Table 15).

Uses the R² of all 63 tool combinations from 09_tools_regression.py (tools_combinations.csv) plus
the R² of the empty set (training-mean prediction, same 15 folds). A tool's share is its mean gain
in R² over all 720 orders, i.e. sum over S without i of |S|!(6-|S|-1)!/6! * [R²(S+i) - R²(S)].
Shares sum to R²(all tools) - R²(empty set). Exact; no models are refitted.

Input:  results/tools_regression/tools_combinations.csv, results/feature_filtering/features_filtered.csv
Output: results/shapley_decomposition/decomposition_tools.csv
Usage:  python src/analysis/12_shapley_tools.py
"""
import sys
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES_FILTERED_CSV, SHAPLEY_DIR, TOOLS_REGRESSION_COMBOS_CSV
from shapley_utils import outer_splits, r2

OUT_CSV = SHAPLEY_DIR / "decomposition_tools.csv"


def baseline_r2(y):
    """R² of predicting the training mean, same 15 folds."""
    return np.mean([r2(y[te], np.full(len(te), y[tr].mean())) for tr, te in outer_splits(len(y))])


def tool_shapley(value, tools):
    n = len(tools)
    rows = []
    for t in tools:
        others = [o for o in tools if o != t]
        phi = 0.0
        for size in range(n):
            w = factorial(size) * factorial(n - size - 1) / factorial(n)
            for S in combinations(others, size):
                phi += w * (value(set(S) | {t}) - value(set(S)))
        rows.append(phi)
    return np.array(rows)


def main():
    SHAPLEY_DIR.mkdir(parents=True, exist_ok=True)
    combos = pd.read_csv(TOOLS_REGRESSION_COMBOS_CSV)
    df = pd.read_csv(FEATURES_FILTERED_CSV)
    out = []
    for target, c in combos.groupby("target", sort=False):
        tools = c.loc[c["n_tools"] == 1, "tools"].tolist()
        r2_of = {frozenset(s.split(" + ")): v for s, v in zip(c["tools"], c["r2_mean"])}
        y = df.loc[df[target].notna(), target].values
        base = baseline_r2(y)
        r2_of[frozenset()] = base

        def value(S):
            return r2_of[frozenset(S)]

        phi = tool_shapley(value, tools)
        full = value(tools)
        res = pd.DataFrame({
            "target": target, "tool": tools,
            "shapley_r2": phi,
            "share_pct": 100 * phi / (full - base),
            "r2_alone": [value({t}) for t in tools],
            "unique_r2": [full - value(set(tools) - {t}) for t in tools],
            "r2_all_tools": full, "r2_baseline": base,
        }).sort_values("shapley_r2", ascending=False)
        assert abs(phi.sum() - (full - base)) < 1e-9  # efficiency: shares sum to R²
        out.append(res)
    pd.concat(out, ignore_index=True).round(4).to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()
