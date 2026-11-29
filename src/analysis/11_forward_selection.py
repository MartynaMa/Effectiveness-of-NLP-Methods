"""Forward selection and top-k selection with nested cross-validation (Table 14, Figure 2).

Forward selection on a training set: the candidate pool is the POOL features with the largest
|Spearman rho| (pool 50; robustness: pool 100); at each step the candidate that most increases
the inner-CV R² (RepeatedKFold 5 x 2, Ridge alpha = 1 on standardised features, paired over the
same 10 splits) is added. The whole procedure is repeated in each of the 15 outer folds
(RepeatedKFold 5 x 3, seed 42) and the model with the first k features (RidgeCV, alpha tuned on the
training part) is scored on the test part, k = 1..50. Top-k (k features with the largest |rho|)
and the full model (RidgeCV on all features) use the same folds.
Descriptive outputs (path, step margins, first-feature candidates, stability) use the full data.

Output: results/forward_selection/forward_*.csv, forward_curve.png / .pdf
Usage:  python src/analysis/11_forward_selection.py [--plot-only]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import FEATURES_FILTERED_CSV, FORWARD_DIR

# Settings
TARGETS = ["transparency_ratio", "methods_general_ratio", "methods_questionnaire_ratio", "results_ratio",
           "conclusions_ratio"]  # significant in the permutation test
TOOLS = {
    "TAALES": "_TAALES", "TAASSC": "_TAASSC", "TAACO": "_TAACO",
    "TAALED": "_TAALED", "Readability": "_Readability", "SEANCE": "_component_SEANCE",
}
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]

VARIANTS = {"forward_pool50": (50, 50),     # name: (pool size, number of steps)
            "forward_pool100": (100, 50)}
KBEST_MAX = 50                       # top-k: k = 1..KBEST_MAX
THRESHOLDS = [0.50, 0.75, 0.90]      # fractions of the full-model R²
RIDGE_ALPHA = 1.0                    # ordering of features (candidate scoring)
TUNE_ALPHA_IN_EVALUATION = True      # outer-fold R² for each k: alpha tuned by RidgeCV
FULL_MODEL_ALPHAS = np.logspace(-2, 4.5, 27)  # RidgeCV grid, as in 08_permutation_test.py
INNER_SPLITS, INNER_REPEATS = 5, 2   # candidate scoring
OUTER_SPLITS, OUTER_REPEATS = 5, 3   # nested evaluation
RANDOM_STATE = 42

CURVE_CSV = FORWARD_DIR / "forward_curve.csv"
THRESHOLDS_CSV = FORWARD_DIR / "forward_thresholds.csv"
PATH_CSV = FORWARD_DIR / "forward_path.csv"
MARGINS_CSV = FORWARD_DIR / "forward_step_margins.csv"
FIRST_CSV = FORWARD_DIR / "forward_first_candidates.csv"
STABILITY_CSV = FORWARD_DIR / "forward_stability.csv"
FIGURE_STEM = FORWARD_DIR / "forward_curve"

SECTION_NAMES = {
    "methods_general_ratio": "Methods General", "results_ratio": "Results",
    "transparency_ratio": "Transparency", "conclusions_ratio": "Conclusions",
    "methods_questionnaire_ratio": "Methods Questionnaire",
}
METHOD_STYLE = {  # (label, colour, line style)
    "forward_pool50": ("Forward selection, pool 50", "black", "-"),
    "forward_pool100": ("Forward selection, pool 100", "black", "--"),
    "kbest": ("Top-k by |ρ|", "0.55", "-"),
}


def tool_of(feature):
    return next((t for t, s in TOOLS.items() if feature.endswith(s)), "?")


def spearman(X, y):
    """Signed Spearman rho of every column of X with y."""
    Xr, yr = rankdata(X, axis=0), rankdata(y)
    Xr = (Xr - Xr.mean(0)) / (Xr.std(0) + 1e-12)
    yr = (yr - yr.mean()) / yr.std()
    return Xr.T @ yr / len(yr)


def r2(y_true, y_pred):
    return 1 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()


def standardize(train, test):
    mu, sd = train.mean(0), train.std(0) + 1e-12
    return (train - mu) / sd, (test - mu) / sd


def prepare(X_tr, y_tr, X_te, y_te):
    """Standardise on the training part and precompute the matrices for fast Ridge."""
    A, B = standardize(X_tr, X_te)
    ymean = y_tr.mean()
    return A.T @ A, A.T @ (y_tr - ymean), B, y_te, ymean


def ridge_r2(prep, cols):
    """Test R² of Ridge (alpha = RIDGE_ALPHA) on columns `cols`."""
    G, Xty, B, y_te, ymean = prep
    beta = np.linalg.solve(G[np.ix_(cols, cols)] + RIDGE_ALPHA * np.eye(len(cols)), Xty[cols])
    return r2(y_te, B[:, cols] @ beta + ymean)


def r2_by_k(X_tr, y_tr, X_te, y_te, order):
    """Test R² of models with the first k = 1..len(order) features of `order`; alpha tuned by RidgeCV
    on the training part (TUNE_ALPHA_IN_EVALUATION) or fixed at RIDGE_ALPHA."""
    A, B = standardize(X_tr[:, order], X_te[:, order])
    if not TUNE_ALPHA_IN_EVALUATION:
        prep = prepare(X_tr[:, order], y_tr, X_te[:, order], y_te)
        return [ridge_r2(prep, list(range(k))) for k in range(1, len(order) + 1)]
    return [r2(y_te, RidgeCV(alphas=FULL_MODEL_ALPHAS).fit(A[:, :k], y_tr).predict(B[:, :k]))
            for k in range(1, len(order) + 1)]


def forward_path(X, y, pool_size, n_steps):
    """Forward selection on (X, y). Returns the pool indices (ordered by |rho|), the steps (winner,
    runner-up and their R² in the 10 inner splits) and `first`: mean R² of every step-1 candidate."""
    pool = np.argsort(-np.abs(spearman(X, y)))[:pool_size]
    Xp = X[:, pool]
    inner = RepeatedKFold(n_splits=INNER_SPLITS, n_repeats=INNER_REPEATS, random_state=RANDOM_STATE)
    preps = [prepare(Xp[tr], y[tr], Xp[te], y[te]) for tr, te in inner.split(Xp)]

    chosen, remaining, steps, first = [], list(range(len(pool))), [], None
    for _ in range(min(n_steps, len(pool))):
        scores = np.array([[ridge_r2(p, chosen + [j]) for p in preps] for j in remaining])
        means = scores.mean(1)
        if first is None:
            first = dict(zip([pool[j] for j in remaining], means))
        order = np.argsort(-means)
        win, second = order[0], (order[1] if len(order) > 1 else None)
        steps.append({
            "feature": pool[remaining[win]], "scores": scores[win],
            "runner_up": None if second is None else pool[remaining[second]],
            "runner_up_scores": None if second is None else scores[second],
        })
        chosen.append(remaining.pop(win))
    return pool, steps, first


def analyse_target(df, features, target):
    mask = df[target].notna()
    X, y = df.loc[mask, features].values, df.loc[mask, target].values
    names = np.array(features)
    rho = spearman(X, y)
    outer = list(RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS,
                               random_state=RANDOM_STATE).split(X))
    n_folds = len(outer)

    # full model
    full = Pipeline([("scaler", StandardScaler()), ("model", RidgeCV(alphas=FULL_MODEL_ALPHAS))])
    r2_full = cross_val_score(full, X, y, cv=outer, scoring="r2").mean()

    # nested evaluation: forward selection (both pools) and top-k
    fold_r2 = {m: [] for m in list(VARIANTS) + ["kbest"]}
    fold_paths = {m: [] for m in VARIANTS}
    for tr, te in outer:
        for m, (pool_size, n_steps) in VARIANTS.items():
            _, steps, _ = forward_path(X[tr], y[tr], pool_size, n_steps)
            order = [s["feature"] for s in steps]
            fold_paths[m].append(order)
            fold_r2[m].append(r2_by_k(X[tr], y[tr], X[te], y[te], order))
        kbest_order = list(np.argsort(-np.abs(spearman(X[tr], y[tr])))[:KBEST_MAX])
        fold_r2["kbest"].append(r2_by_k(X[tr], y[tr], X[te], y[te], kbest_order))

    curve = []
    for m, rows in fold_r2.items():
        a = np.array(rows)  # folds x k
        for k in range(a.shape[1]):
            curve.append({"target": target, "method": m, "k": k + 1, "r2_mean": a[:, k].mean(),
                          "r2_sd": a[:, k].std(), "r2_se": a[:, k].std() / np.sqrt(n_folds),
                          "r2_full_model": r2_full})
    curve = pd.DataFrame(curve)

    # full-data path (descriptive), step margins, first-feature candidates, stability
    paths, margins, firsts, stabs = [], [], [], []
    ranks = rankdata(X, axis=0)
    for m, (pool_size, n_steps) in VARIANTS.items():
        pool, steps, first = forward_path(X, y, pool_size, n_steps)
        order = [s["feature"] for s in steps]

        # sign of the feature when added (model with the features of steps 1..k)
        A = (X[:, order] - X[:, order].mean(0)) / (X[:, order].std(0) + 1e-12)
        coef_added = [np.linalg.solve(A[:, :k].T @ A[:, :k] + RIDGE_ALPHA * np.eye(k),
                                      A[:, :k].T @ (y - y.mean()))[-1] for k in range(1, len(order) + 1)]
        r2_after = [s["scores"].mean() for s in steps]
        paths.append(pd.DataFrame({
            "target": target, "method": m, "step": range(1, len(order) + 1),
            "feature": names[order], "tool": [tool_of(f) for f in names[order]],
            "r2_cv_after": r2_after, "r2_gain": np.diff([0.0] + r2_after),
            "direction_when_added": np.where(np.array(coef_added) > 0, "↑", "↓"),
            "coef_when_added": coef_added, "spearman_rho": rho[order],
        }))

        for k, s in enumerate(steps, start=1):
            row = {"target": target, "method": m, "step": k, "winner": names[s["feature"]],
                   "winner_r2": s["scores"].mean()}
            if s["runner_up"] is not None:
                diff = s["scores"] - s["runner_up_scores"]  # paired over the 10 inner splits
                se = diff.std() / np.sqrt(len(diff))
                row.update({"runner_up": names[s["runner_up"]], "runner_up_r2": s["runner_up_scores"].mean(),
                            "margin": diff.mean(), "margin_se": se,
                            "verdict": "tie" if diff.mean() < se else "clear"})
            margins.append(row)

        first_in_folds = pd.Series([p[0] for p in fold_paths[m]]).value_counts()
        fc = pd.DataFrame({"feature_idx": list(first), "r2_cv_alone": list(first.values())})
        fc = fc.sort_values("r2_cv_alone", ascending=False)
        fc["gap_to_best"] = fc["r2_cv_alone"].iloc[0] - fc["r2_cv_alone"]
        firsts.append(pd.DataFrame({
            "target": target, "method": m, "rank": range(1, len(fc) + 1),
            "feature": names[fc["feature_idx"]], "tool": [tool_of(f) for f in names[fc["feature_idx"]]],
            "r2_cv_alone": fc["r2_cv_alone"].values, "gap_to_best": fc["gap_to_best"].values,
            "spearman_rho": rho[fc["feature_idx"]],
            "chosen_first_pct": [100 * first_in_folds.get(j, 0) / n_folds for j in fc["feature_idx"]],
        }))

        # stability: feature positions in the 15 outer-fold paths
        pos = pd.DataFrame([{j: p for p, j in enumerate(order_f, start=1)} for order_f in fold_paths[m]])
        top10 = [j for j in pos.columns if (pos[j] <= 10).any()]
        # most similar pool feature (|Spearman rho| between features, full data), excluding itself
        sim = np.abs(np.corrcoef(ranks[:, top10 + list(pool)], rowvar=False))[:len(top10), len(top10):]
        for a, j in enumerate(top10):
            if j in pool:
                sim[a, list(pool).index(j)] = -1
        nearest = [pool[b] for b in sim.argmax(1)]
        stab = pd.DataFrame({
            "target": target, "method": m, "feature": names[top10],
            "tool": [tool_of(f) for f in names[top10]],
            "in_top5_pct": [100 * (pos[j] <= 5).sum() / n_folds for j in top10],
            "in_top10_pct": [100 * (pos[j] <= 10).sum() / n_folds for j in top10],
            "mean_position": [pos[j].mean() for j in top10],
            "spearman_rho": rho[top10],
            "most_similar_in_pool": names[nearest], "similarity_abs_rho": sim.max(1),
        })
        if pool_size > n_steps:  # otherwise every pool feature is always on the path
            stab["in_path_pct"] = [100 * pos[j].notna().sum() / n_folds for j in top10]
        stabs.append(stab.sort_values(["in_top5_pct", "in_top10_pct"], ascending=False))

    return curve, pd.concat(paths), pd.DataFrame(margins), pd.concat(firsts), pd.concat(stabs)


def thresholds_table(curve):
    rows = []
    for (target, m), c in curve.groupby(["target", "method"], sort=False):
        r2_full = c["r2_full_model"].iloc[0]
        best = c.loc[c["r2_mean"].idxmax()]
        row = {"target": target, "method": m, "r2_full_model": r2_full,
               "max_r2": best["r2_mean"], "k_at_max": int(best["k"]),
               "max_pct_of_full": 100 * best["r2_mean"] / r2_full,
               "k_1se": int(c.loc[c["r2_mean"] >= best["r2_mean"] - best["r2_se"], "k"].min())}
        for p in THRESHOLDS:  # NaN = not reached, or full-model R² <= 0
            reached = c.loc[c["r2_mean"] >= p * r2_full, "k"]
            row[f"k_{int(p * 100)}pct"] = int(reached.min()) if len(reached) and r2_full > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_curve(curve, out_stem):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Times New Roman", "Helvetica", "DejaVu Sans"],
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    })
    targets = [t for t in SECTION_NAMES if t in set(curve["target"])]
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5), sharex=True, sharey=True)
    for ax, target in zip(axes.flat, targets):
        c = curve[curve["target"] == target]
        main = c[c["method"] == "forward_pool50"]
        ax.fill_between(main["k"], main["r2_mean"] - main["r2_se"], main["r2_mean"] + main["r2_se"],
                        color="0.85", linewidth=0)
        for m, (_, color, ls) in METHOD_STYLE.items():
            s = c[c["method"] == m]
            ax.plot(s["k"], s["r2_mean"], color=color, linestyle=ls, linewidth=1.2)
        ax.axhline(c["r2_full_model"].iloc[0], color="0.3", linewidth=0.9, linestyle="-.")
        ax.axhline(0, color="0.6", linewidth=0.7, linestyle=":")
        ax.set_title(SECTION_NAMES[target], fontsize=10)

    legend_ax = axes.flat[len(targets)]  # free panel holds the legend
    legend_ax.axis("off")
    handles = [plt.Line2D([], [], color=col, linestyle=ls, linewidth=1.2, label=lab)
               for lab, col, ls in METHOD_STYLE.values()]
    handles += [plt.Rectangle((0, 0), 1, 1, color="0.85", label="± 1 SE (pool 50)"),
                plt.Line2D([], [], color="0.3", linestyle="-.", linewidth=0.9, label="All features (Ridge)")]
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=9)
    for ax in axes.flat[len(targets) + 1:]:
        ax.set_visible(False)
    for ax in axes[0]:  # x tick labels on the top row too (bottom-right panel is the legend)
        ax.tick_params(labelbottom=True)

    fig.supxlabel("Number of features", fontsize=10)
    fig.supylabel("Mean cross-validated $R^2$", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Forward and top-k selection (Table 14, Figure 2).")
    parser.add_argument("--plot-only", action="store_true",
                        help="only redraw the figure from the saved forward_curve.csv")
    args = parser.parse_args()

    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot_curve(pd.read_csv(CURVE_CSV), FIGURE_STEM)
        return

    df = pd.read_csv(FEATURES_FILTERED_CSV)
    features = [c for c in df.columns
                if any(c.endswith(s) for s in TOOLS.values()) and c not in LENGTH_DUPLICATES]

    out = {"curve": [], "path": [], "margins": [], "first": [], "stab": []}
    for target in TARGETS:
        print(target)
        for key, part in zip(out, analyse_target(df, features, target)):
            out[key].append(part)

    curve = pd.concat(out["curve"], ignore_index=True)
    thr = thresholds_table(curve)
    curve.round(4).to_csv(CURVE_CSV, index=False)
    thr.round(4).to_csv(THRESHOLDS_CSV, index=False)
    pd.concat(out["path"], ignore_index=True).round(4).to_csv(PATH_CSV, index=False)
    margins = pd.concat(out["margins"], ignore_index=True)
    margins.round(4).to_csv(MARGINS_CSV, index=False)
    pd.concat(out["first"], ignore_index=True).round(4).to_csv(FIRST_CSV, index=False)
    pd.concat(out["stab"], ignore_index=True).round(4).to_csv(STABILITY_CSV, index=False)
    plot_curve(curve, FIGURE_STEM)

    # sanity check: at k = 50, forward selection with a pool of 50 and top-k use the same features
    c = curve.set_index(["target", "method", "k"])["r2_mean"]
    for target in TARGETS:
        diff = abs(c[(target, "forward_pool50", 50)] - c[(target, "kbest", 50)])
        if diff > 1e-8:
            print(f"Warning: {target}: k = 50 forward_pool50 != kbest (difference {diff:.2e})")
    print(f"Saved {FORWARD_DIR}")


if __name__ == "__main__":
    main()