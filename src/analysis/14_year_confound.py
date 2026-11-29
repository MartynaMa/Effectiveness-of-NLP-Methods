"""Post-hoc check of publication year as a confounder (Appendix F; Tables F1 and F2).

Year is taken from BIBTEXKEY (e.g. "White2015-WHIEPI-5" -> 2015).
1. Association of year with the ratio scores: Spearman correlations, Holm correction (6 sections).
   Correlations with text length (log Word Count_TAALES) are reported for comparison.
2. Association of year with each feature: Spearman correlations with Bonferroni correction (Table F2).
3. On the same 15 folds (RepeatedKFold 5 x 3), for each section:
   - R² of year alone (year + year², linear regression),
   - R² of the linguistic features alone (Ridge),
   - R² of year + features: in each fold the ratio is first regressed on year (OLS) and Ridge on
     the features predicts the residuals, so year is not penalised together with the features,
   - the gain in R² from the features over year (delta), its SE and the number of folds with delta > 0.

Usage: python src/analysis/14_year_confound.py
Outputs: results/year_confound/confound_r2.csv, features_year_correlations.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    FEATURES_FILTERED_CSV,
    YEAR_CONFOUND_DIR,
    YEAR_CONFOUND_R2_CSV,
    YEAR_CONFOUND_FEATURES_CSV,
)

# Settings
TOOL_SUFFIXES = ["_TAALES", "_TAASSC", "_TAACO", "_TAALED", "_Readability", "_component_SEANCE"]
EXCLUDED_TARGETS = ["methods_non_questionnaire_ratio"]
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]
LENGTH_FEATURE = "Word Count_TAALES"
ALPHAS = np.logspace(-2, 4.5, 27)
OUTER_SPLITS, OUTER_REPEATS = 5, 3
RANDOM_STATE = 42


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def ridge_fit_predict(X_tr, y_tr, X_te):
    sc = StandardScaler().fit(X_tr)
    return RidgeCV(alphas=ALPHAS).fit(sc.transform(X_tr), y_tr).predict(sc.transform(X_te))


def ols_fit_predict(C_tr, y_tr, C_te):
    ols = LinearRegression().fit(C_tr, y_tr)
    return ols.predict(C_te), ols.predict(C_tr)


def main():
    YEAR_CONFOUND_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_FILTERED_CSV)
    features = [c for c in df.columns
                if any(c.endswith(s) for s in TOOL_SUFFIXES) and c not in LENGTH_DUPLICATES]
    targets = [c for c in df.columns if c.endswith("_ratio") and c not in EXCLUDED_TARGETS]

    year = df["BIBTEXKEY"].str.extract(r"(\d{4})")[0].astype(float)
    if year.isna().any():
        print(f"Warning: no year for {year.isna().sum()} articles")
    controls = pd.DataFrame({
        "year": year,
        "year2": (year - year.mean()) ** 2,
        "log_length": np.log(df[LENGTH_FEATURE]),
    })
    year_cols = ["year", "year2"]

    rows = []
    for target in targets:
        mask = (df[target].notna() & year.notna()).values
        y = df.loc[mask, target].values
        X = df.loc[mask, features].values
        C = controls.loc[mask]

        scores = {"year": [], "features": [], "year_features": []}
        Cy = C[year_cols].values
        for tr, te in RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS,
                                    random_state=RANDOM_STATE).split(X):
            p_year_te, p_year_tr = ols_fit_predict(Cy[tr], y[tr], Cy[te])
            scores["year"].append(r2_score(y[te], p_year_te))
            scores["features"].append(r2_score(y[te], ridge_fit_predict(X[tr], y[tr], X[te])))
            # Year (OLS) first, then Ridge on the features predicts the residuals
            p_both = p_year_te + ridge_fit_predict(X[tr], y[tr] - p_year_tr, X[te])
            scores["year_features"].append(r2_score(y[te], p_both))

        s = {k: np.array(v) for k, v in scores.items()}
        delta = s["year_features"] - s["year"]
        rows.append({
            "target": target, "n": int(mask.sum()),
            **{f"r2_{k}": v.mean() for k, v in s.items()},
            "delta_features": delta.mean(), "delta_se": delta.std() / np.sqrt(len(delta)),
            "folds_delta_positive": f"{(delta > 0).sum()}/{len(delta)}",
            "rho_year_ratio": spearmanr(year[mask], y)[0],
            "p_year_ratio": spearmanr(year[mask], y)[1],
            "rho_length_ratio": spearmanr(C["log_length"], y)[0],
            "p_length_ratio": spearmanr(C["log_length"], y)[1],
        })

    res = pd.DataFrame(rows)
    res["p_year_ratio_holm"] = holm(res["p_year_ratio"])
    res["p_length_ratio_holm"] = holm(res["p_length_ratio"])
    res.to_csv(YEAR_CONFOUND_R2_CSV, index=False)

    # Association of year and text length with the features
    log_len = np.log(df[LENGTH_FEATURE])
    fy = pd.DataFrame({
        "feature": features,
        "rho_with_year": [spearmanr(year, df[f], nan_policy="omit")[0] for f in features],
        "p_with_year": [spearmanr(year, df[f], nan_policy="omit")[1] for f in features],
        "rho_with_length": [spearmanr(log_len, df[f], nan_policy="omit")[0] for f in features],
    })
    fy["p_bonferroni"] = np.minimum(fy["p_with_year"] * len(fy), 1)
    fy["abs_rho"] = fy["rho_with_year"].abs()
    fy = fy.sort_values("abs_rho", ascending=False).drop(columns="abs_rho")
    fy.round(4).to_csv(YEAR_CONFOUND_FEATURES_CSV, index=False)
    print(f"Saved {YEAR_CONFOUND_DIR}")


if __name__ == "__main__":
    main()
