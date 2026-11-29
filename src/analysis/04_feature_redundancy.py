"""Correlation structure among the filtered features (redundancy after filtering, Section 4.5).

- distribution of |Spearman rho| over all feature pairs (share of pairs >= .3/.5/.7/.8, median),
- share of features with at least one close partner (|rho| >= .5/.7/.8; reported in the thesis as
  86%, 57% and 32%) and the nearest partner of each feature,
- pairs with |rho| >= .7 within the same tool vs between tools,
- groups of similar features: complete-linkage hierarchical clustering on 1 - |rho|
  (at threshold .7 every pair within a group has |rho| >= .7; .5 is also stored),
- effective number of dimensions: principal components of the correlation matrix needed for
  50/80/90% of the variance and the participation ratio.

Input:   results/feature_filtering/features_filtered.csv
Outputs: results/feature_redundancy/redundancy_summary.csv, redundancy_features.csv, redundancy_groups.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import FEATURE_REDUNDANCY_DIR, FEATURES_FILTERED_CSV

TOOLS = {
    "TAALES": "_TAALES", "TAASSC": "_TAASSC", "TAACO": "_TAACO",
    "TAALED": "_TAALED", "Readability": "_Readability", "SEANCE": "_component_SEANCE",
}
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]
PAIR_THRESHOLDS = [0.3, 0.5, 0.7, 0.8]
GROUP_THRESHOLDS = [0.7, 0.5]

OUT_DIR = FEATURE_REDUNDANCY_DIR
SUMMARY_CSV = OUT_DIR / "redundancy_summary.csv"
FEATURES_CSV = OUT_DIR / "redundancy_features.csv"
GROUPS_CSV = OUT_DIR / "redundancy_groups.csv"


def tool_of(feature):
    return next((t for t, s in TOOLS.items() if feature.endswith(s)), "?")


def correlation_structure(X, features):
    C = np.corrcoef(rankdata(X, axis=0), rowvar=False)  # Spearman = Pearson on ranks
    A = np.abs(C)
    iu = np.triu_indices(len(features), 1)
    pairs = A[iu]
    tools = np.array([tool_of(f) for f in features])
    same_tool = tools[iu[0]] == tools[iu[1]]

    summary = [("n_features", len(features)), ("n_pairs", len(pairs)),
               ("median_abs_rho", np.median(pairs))]
    for t in PAIR_THRESHOLDS:
        summary.append((f"pairs_pct_abs_rho_ge_{t}", 100 * (pairs >= t).mean()))
    A_off = A.copy()
    np.fill_diagonal(A_off, 0)
    max_partner = A_off.max(1)
    for t in [0.5, 0.7, 0.8]:
        summary.append((f"features_pct_with_partner_ge_{t}", 100 * (max_partner >= t).mean()))
    summary += [("pairs_ge_0.7_same_tool", int(((pairs >= 0.7) & same_tool).sum())),
                ("pairs_ge_0.7_between_tools", int(((pairs >= 0.7) & ~same_tool).sum()))]

    # complete linkage: every pair within a group has |rho| >= threshold
    D = 1 - A
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="complete")
    groups = pd.DataFrame({"feature": features, "tool": tools})
    for t in GROUP_THRESHOLDS:
        g = fcluster(Z, 1 - t, criterion="distance")
        sizes = pd.Series(g).value_counts()
        groups[f"group_{t}"] = g
        groups[f"group_{t}_size"] = groups[f"group_{t}"].map(sizes)
        summary += [(f"groups_{t}_n", len(sizes)), (f"groups_{t}_singletons", int((sizes == 1).sum())),
                    (f"groups_{t}_largest", int(sizes.max()))]

    ev = np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)
    cum = np.cumsum(ev) / ev.sum()
    for q in [0.5, 0.8, 0.9]:
        summary.append((f"pca_components_for_{int(q * 100)}pct", int(np.searchsorted(cum, q) + 1)))
    summary.append(("participation_ratio", ev.sum() ** 2 / (ev ** 2).sum()))

    nearest = A_off.argmax(1)
    feat = pd.DataFrame({"feature": features, "tool": tools, "max_abs_rho": max_partner,
                         "nearest_feature": np.array(features)[nearest],
                         "nearest_same_tool": tools[nearest] == tools})
    return pd.DataFrame(summary, columns=["metric", "value"]), feat, groups


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_FILTERED_CSV)
    features = [c for c in df.columns
                if any(c.endswith(s) for s in TOOLS.values()) and c not in LENGTH_DUPLICATES]

    summary, feat, groups = correlation_structure(df[features].values, features)
    summary.round(4).to_csv(SUMMARY_CSV, index=False)
    feat.round(4).to_csv(FEATURES_CSV, index=False)
    groups.to_csv(GROUPS_CSV, index=False)
    print(f"Saved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
