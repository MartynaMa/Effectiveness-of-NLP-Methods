"""Spearman correlations of the linguistic features with the section ratio scores (RQ1).

Features: all TAALES, TAALED, TAASSC, TAACO and Readability features plus the 20 SEANCE components;
constant columns, Bin_Readability and duplicate text-length measures are skipped (as in the models).
Multiple testing: Benjamini-Hochberg FDR, separately within each section.

Default: filtered features (323; Tables 6-8, Appendix Table C1 "after").
--before-filtering: all features before filtering (Appendix Table C1 "before"); output files get
the suffix "_before_filtering".

Outputs: results/correlations/correlations_{all,top10,best_per_tool,summary}[_before_filtering].csv
Usage:   python src/analysis/05_correlations.py [--before-filtering]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (MERGED_FEATURES_CSV, CORRELATIONS_DIR, CORRELATIONS_ALL_CSV,
                    CORRELATIONS_TOP_CSV, CORRELATIONS_SUMMARY_CSV,
                    CORRELATIONS_BEST_PER_TOOL_CSV, FEATURES_FILTERED_CSV)

SECTIONS = [
    "transparency",
    "theoretical_background",
    "methods_general",
    "methods_questionnaire",
    "results",
    "conclusions",
]
TOOLS = ["TAALES", "TAALED", "TAASSC", "TAACO", "Readability", "SEANCE"]
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]  # duplicates of Word Count
ALPHA = 0.05
TOP_N = 10


def select_features(df):
    """SEANCE components only; no constant columns, Bin_Readability or duplicate length measures."""
    features = []
    for col in df.columns:
        if not col.endswith(tuple(f"_{t}" for t in TOOLS)):
            continue
        if col.endswith("_SEANCE") and "_component_" not in col:
            continue
        if col == "Bin_Readability" or col in LENGTH_DUPLICATES:
            continue
        if df[col].nunique(dropna=True) <= 1:  # constant column
            continue
        features.append(col)
    return features


def fdr_bh(p):
    """Benjamini-Hochberg adjustment; NaN p-values stay NaN and do not affect the others."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = len(q)
    order = np.argsort(q)
    ranked = q[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(n)
    tmp[order] = np.minimum(ranked, 1)
    out[ok] = tmp
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--before-filtering", action="store_true",
                        help="use all features before filtering (Appendix C1 variant)")
    filtered = not parser.parse_args().before_filtering

    source = FEATURES_FILTERED_CSV if filtered else MERGED_FEATURES_CSV
    suffix = "" if filtered else "_before_filtering"
    df = pd.read_csv(source, keep_default_na=False, na_values=[""])
    features = select_features(df)

    rows = []
    for section in SECTIONS:
        target = f"{section}_ratio"
        sub = df[df[target].notna()]
        for f in features:
            rho, p = spearmanr(sub[f], sub[target])
            rows.append({
                "section": section,
                "feature": f,
                "tool": f.rsplit("_", 1)[-1],
                "n": len(sub),
                "rho": rho,
                "p": p,
            })

    res = pd.DataFrame(rows)
    res["p_fdr"] = res.groupby("section")["p"].transform(fdr_bh)  # FDR osobno w każdej sekcji
    res["significant"] = res["p_fdr"] < ALPHA
    res["abs_rho"] = res["rho"].abs()
    res = res.sort_values(["section", "abs_rho"], ascending=[True, False])

    # top N cech dla każdej sekcji
    top = res.groupby("section", sort=False).head(TOP_N)

    # najlepsza cecha z każdego narzędzia dla każdej sekcji
    best_per_tool = res.groupby(["section", "tool"], sort=False).head(1)

    # podsumowanie dla sekcji
    summary = res.groupby("section", sort=False).agg(
        n=("n", "first"),
        n_features=("feature", "count"),
        n_significant=("significant", "sum"),
        max_abs_rho=("abs_rho", "max"),
    )
    best = res.loc[res.groupby("section", sort=False)["abs_rho"].idxmax(),
                   ["section", "feature", "rho"]].set_index("section")
    summary = summary.join(best.rename(columns={"feature": "best_feature", "rho": "best_rho"}))
    summary = summary.reindex(SECTIONS)

    CORRELATIONS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["section", "feature", "tool", "n", "rho", "p", "p_fdr", "significant"]

    def out_path(path):
        return path.with_name(path.stem + suffix + path.suffix)

    def save(table, path):
        out = table[cols].copy()
        out["rho"] = out["rho"].round(4)
        out.to_csv(out_path(path), index=False, float_format="%.6g")

    save(res, CORRELATIONS_ALL_CSV)
    save(top, CORRELATIONS_TOP_CSV)
    save(best_per_tool, CORRELATIONS_BEST_PER_TOOL_CSV)
    summary.round(4).to_csv(out_path(CORRELATIONS_SUMMARY_CSV))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()