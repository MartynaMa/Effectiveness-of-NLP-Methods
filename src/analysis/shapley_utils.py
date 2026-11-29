"""Shared helpers for the Shapley (LMG) decomposition of cross-validated R² (12_, 13_ scripts).

The value of a feature set S is the mean R² of a Ridge model on S over the common 15 outer folds
(RepeatedKFold 5 x 3, seed 42). In each fold the features are standardised on the training part,
alpha is chosen separately for each feature set by leave-one-out on the training part (grid
0.01 ... ~31,600), and R² is computed on the test part. The empty set predicts the training mean.

A feature's Shapley value is its mean marginal gain in value over orders of addition (all orders
for up to EXACT_MAX_FEATURES players, otherwise random orders). The values sum to
value(all features) - value(empty set).
"""
from itertools import permutations

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import RepeatedKFold

ALPHAS = np.logspace(-2, 4.5, 27)
OUTER_SPLITS, OUTER_REPEATS = 5, 3
RANDOM_STATE = 42
EXACT_MAX_FEATURES = 7  # all 7! = 5040 orders up to 7 players, random orders above

TOOLS = {
    "TAALES": "_TAALES", "TAASSC": "_TAASSC", "TAACO": "_TAACO",
    "TAALED": "_TAALED", "Readability": "_Readability", "SEANCE": "_component_SEANCE",
}
LENGTH_DUPLICATES = ["nwords_TAASSC", "basic_ncontent_tokens_TAALED"]


def tool_of(feature):
    return next((t for t, s in TOOLS.items() if feature.endswith(s)), "?")


def feature_columns(df):
    return [c for c in df.columns
            if any(c.endswith(s) for s in TOOLS.values()) and c not in LENGTH_DUPLICATES]


def spearman(X, y):
    """Signed Spearman rho of every column of X with y."""
    Xr, yr = rankdata(X, axis=0), rankdata(y)
    Xr = (Xr - Xr.mean(0)) / (Xr.std(0) + 1e-12)
    yr = (yr - yr.mean()) / yr.std()
    return Xr.T @ yr / len(yr)


def outer_splits(n):
    return list(RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS,
                              random_state=RANDOM_STATE).split(np.zeros(n)))


def r2(y_true, y_pred):
    return 1 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()


class SubsetValue:
    """Cross-validated R² of Ridge (alpha tuned per feature set and fold) for any subset of the
    columns of X. Results are cached because random orders revisit the same subsets."""

    def __init__(self, X, y):
        self.folds = []
        for tr, te in outer_splits(len(y)):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
            ym = y[tr].mean()
            self.folds.append(((X[tr] - mu) / sd, y[tr] - ym, (X[te] - mu) / sd, y[te], ym))
        self.cache = {frozenset(): np.mean([r2(yte, np.full(len(yte), ym))
                                            for _, _, _, yte, ym in self.folds])}

    @staticmethod
    def _fit_predict(A, yc, B):
        """Ridge on centred data; alpha chosen by leave-one-out on the training part."""
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        Uty = U.T @ yc
        s2 = s ** 2
        shrink = s2[:, None] / (s2[:, None] + ALPHAS[None, :])         # components x alpha
        fitted = U @ (shrink * Uty[:, None])                           # n x alpha
        lev = (U ** 2) @ shrink + 1.0 / len(yc)                        # leverage (+ intercept)
        loo = ((yc[:, None] - fitted) / (1 - lev)) ** 2
        a = ALPHAS[np.argmin(loo.sum(0))]
        beta = Vt.T @ (s / (s2 + a) * Uty)
        return B @ beta

    def __call__(self, cols):
        key = frozenset(cols)
        if key not in self.cache:
            c = sorted(key)
            self.cache[key] = np.mean([r2(yte, self._fit_predict(A[:, c], yc, B[:, c]) + ym)
                                       for A, yc, B, yte, ym in self.folds])
        return self.cache[key]

    @property
    def baseline(self):
        return self.cache[frozenset()]


def shapley(value, p, n_permutations, seed=RANDOM_STATE):
    """Shapley values for p players: exact (all orders) up to EXACT_MAX_FEATURES players, otherwise
    n_permutations random orders. Returns (means, Monte Carlo SE, exact flag)."""
    exact = p <= EXACT_MAX_FEATURES
    rng = np.random.default_rng(seed)  # one generator for all orders, so the orders differ
    orders = permutations(range(p)) if exact else (rng.permutation(p) for _ in range(n_permutations))
    contrib = []
    for order in orders:
        row, chosen, prev = np.zeros(p), [], value([])
        for j in order:
            chosen.append(j)
            v = value(chosen)
            row[j] = v - prev
            prev = v
        contrib.append(row)
    contrib = np.array(contrib)
    se = np.zeros(p) if exact else contrib.std(0) / np.sqrt(len(contrib))
    return contrib.mean(0), se, exact


def similarity_info(X, names, threshold=0.7):
    """For each column: the most similar other column (|Spearman rho|) and its complete-linkage group
    in which every pair has |rho| >= threshold. Groups are descriptive only."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    C = np.abs(np.corrcoef(rankdata(X, axis=0), rowvar=False))
    np.fill_diagonal(C, 0)
    nearest = C.argmax(1)
    D = 1 - C
    np.fill_diagonal(D, 0)
    groups = fcluster(linkage(squareform(D, checks=False), method="complete"), 1 - threshold,
                      criterion="distance")
    sizes = {g: (groups == g).sum() for g in set(groups)}
    group_id, members = [], []
    names = np.array(names)
    for i, g in enumerate(groups):
        if sizes[g] > 1:
            group_id.append(int(g))
            members.append("; ".join(n for n in names[groups == g] if n != names[i]))
        else:
            group_id.append(None)
            members.append("")
    return {"most_similar": names[nearest], "most_similar_abs_rho": C.max(1),
            "group_07": group_id, "group_07_others": members}
