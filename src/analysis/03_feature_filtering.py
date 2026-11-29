"""Unsupervised feature filtering (Table 5, Appendix Tables B1 and B2).

The target is not used, so the filtering cannot leak information into the models.
  1. Variance filter: drop constant and quasi-constant features (one value in >= 95% of articles).
  2. Correlation filter, within each tool: of every pair with |Spearman rho| > .85 one feature is kept;
     TAALES keeps the feature with higher index coverage, other tools keep the feature with the lower
     mean correlation with the rest of the tool.

Inputs:  data/NLP_tools/merged_features.csv, data/NLP_tools/TAALES/results_<bin>_index_coverage.csv
Outputs: results/feature_filtering/ (filtered feature matrix, logs of dropped features, per-tool summary)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    BINS,
    MERGED_FEATURES_CSV,
    TAALES_DIR,
    FEATURE_FILTERING_DIR,
    FEATURES_FILTERED_CSV,
    DROPPED_CONSTANT_CSV,
    DROPPED_CORRELATED_CSV,
    FILTERING_SUMMARY_CSV,
    KEPT_WITH_DROPPED_CSV,
)

# Column-name suffix identifying the features of each tool
TOOLS = {
    "TAALES": "_TAALES",
    "TAASSC": "_TAASSC",
    "TAACO": "_TAACO",
    "TAALED": "_TAALED",
    "Readability": "_Readability",
    "SEANCE": "_component_SEANCE",  # only the 20 SEANCE components
}

TAALES_COVERAGE_PATTERN = "results_{bin}_index_coverage.csv"

QUASI_CONST = 0.95  # drop a feature if one value occurs in >= 95% of articles
CORR_THR = 0.85     # |Spearman rho| threshold for redundant pairs


def constant_filter(X, thr=QUASI_CONST):
    """Drop features dominated by one value (constant: 100%, quasi-constant: >= thr)."""
    top_share = X.apply(lambda c: c.value_counts(normalize=True, dropna=False).iloc[0])
    to_drop = top_share[top_share >= thr].index
    log = pd.DataFrame({
        "feature": to_drop,
        "reason": np.where(top_share[to_drop] == 1, "constant", "quasi-constant"),
        "top_value_share": top_share[to_drop].round(3).values,
    })
    return X.drop(columns=to_drop), log


def load_taales_coverage():
    """Mean coverage of each TAALES index over all articles (all bins), named <index>_TAALES."""
    frames = []
    for b in BINS:
        path = TAALES_DIR / TAALES_COVERAGE_PATTERN.format(bin=b)
        if not path.exists():
            print(f"Warning: missing coverage file {path.name}")
            continue
        # index_col=False: rows end with a trailing comma, which would otherwise shift the columns
        frames.append(pd.read_csv(path, sep=None, engine="python", index_col=False))
    if not frames:
        return pd.Series(dtype=float)
    cov = pd.concat(frames, ignore_index=True).select_dtypes("number").mean()
    cov.index = [f"{c}_TAALES" for c in cov.index]
    return cov


def correlation_filter(X, priority=None, thr=CORR_THR):
    """Greedy pass over pairs from the most strongly correlated.

    The feature with the higher `priority` is kept (if both have one); otherwise the feature
    with the lower mean correlation with the remaining features.
    """
    corr = X.corr(method="spearman").abs()
    mean_corr = (corr.sum() - 1) / (len(corr) - 1)
    if priority is None:
        priority = pd.Series(dtype=float)

    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    pairs = upper[upper > thr].sort_values(ascending=False)

    dropped, rows = set(), []
    for (a, b), rho in pairs.items():
        if a in dropped or b in dropped:
            continue
        pa, pb = priority.get(a, np.nan), priority.get(b, np.nan)
        if pd.notna(pa) and pd.notna(pb) and pa != pb:
            keep, drop = (a, b) if pa > pb else (b, a)
        else:
            keep, drop = (a, b) if mean_corr[a] <= mean_corr[b] else (b, a)
        dropped.add(drop)
        rows.append({"dropped": drop, "kept": keep, "rho": round(rho, 3),
                     "priority_dropped": priority.get(drop, np.nan),
                     "priority_kept": priority.get(keep, np.nan)})
    return X.drop(columns=sorted(dropped)), pd.DataFrame(rows)


def kept_with_dropped(corr_log, df):
    """List, for each retained feature, all features it replaced (Appendix Table B2).

    If B was dropped in favour of A and A later in favour of C, B is listed under C (the feature
    that was finally retained). rho is the Spearman correlation with that feature.
    """
    replaced_by = dict(zip(corr_log["dropped"], corr_log["kept"]))

    def final_kept(f):
        while f in replaced_by:
            f = replaced_by[f]
        return f

    rows = []
    for _, r in corr_log.iterrows():
        k = final_kept(r["dropped"])
        rho = abs(df[r["dropped"]].corr(df[k], method="spearman"))
        rows.append({"kept_feature": k, "tool": r["tool"], "dropped": r["dropped"], "rho": rho})
    long = pd.DataFrame(rows).sort_values("rho", ascending=False)

    grouped = long.groupby(["kept_feature", "tool"]).agg(
        n_dropped=("dropped", "size"),
        max_rho=("rho", "max"),
        min_rho=("rho", "min"),
        dropped_features=("dropped", lambda s: "; ".join(
            f"{f} (rho={long.loc[i, 'rho']:.3f})" for i, f in s.items())),
    ).reset_index()
    grouped[["max_rho", "min_rho"]] = grouped[["max_rho", "min_rho"]].round(3)
    return grouped.sort_values(["tool", "n_dropped"], ascending=[True, False])


def main():
    FEATURE_FILTERING_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MERGED_FEATURES_CSV)

    coverage = load_taales_coverage()

    feature_cols = [c for c in df.columns if any(c.endswith(s) for s in TOOLS.values())]
    other_cols = [c for c in df.columns if c not in feature_cols]

    nan_cols = df[feature_cols].columns[df[feature_cols].isna().any()]
    if len(nan_cols):
        print(f"Warning: {len(nan_cols)} features have missing values, e.g. {list(nan_cols[:3])}")

    kept, summary, const_logs, corr_logs = [], [], [], []
    for tool, suffix in TOOLS.items():
        X = df[[c for c in df.columns if c.endswith(suffix)]]
        n_start = X.shape[1]

        X, const_log = constant_filter(X)
        n_after_const = X.shape[1]

        priority = coverage if tool == "TAALES" else None
        if tool == "TAALES":
            missing = [c for c in X.columns if c not in coverage.index]
            if missing:
                print(f"Warning: no coverage for {len(missing)} TAALES features "
                      f"(mean correlation decides), e.g. {missing[:5]}")
        X, corr_log = correlation_filter(X, priority=priority)

        kept.extend(X.columns)
        const_logs.append(const_log.assign(tool=tool))
        corr_logs.append(corr_log.assign(tool=tool))
        summary.append({"tool": tool, "start": n_start, "after_constant": n_after_const,
                        "after_correlation": X.shape[1]})

    summary = pd.DataFrame(summary)
    summary.loc[len(summary)] = ["Total", *summary[["start", "after_constant", "after_correlation"]].sum()]

    df[other_cols + kept].to_csv(FEATURES_FILTERED_CSV, index=False)
    pd.concat(const_logs).to_csv(DROPPED_CONSTANT_CSV, index=False)
    corr_log_all = pd.concat(corr_logs, ignore_index=True)
    corr_log_all.to_csv(DROPPED_CORRELATED_CSV, index=False)
    kept_with_dropped(corr_log_all, df).to_csv(KEPT_WITH_DROPPED_CSV, index=False)
    summary.to_csv(FILTERING_SUMMARY_CSV, index=False)
    print(f"Saved results to {FEATURE_FILTERING_DIR}")


if __name__ == "__main__":
    main()