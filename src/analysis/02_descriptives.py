"""Descriptive statistics of the section ratio scores (Table 4) and their boxplot (Figure 1).

For each X-PHI TQRI section: number of articles, number of items, maximum possible score,
and mean/SD/min/max of the raw score and mean/SD/median/min/max of the ratio score.

Input:   data/NLP_tools/merged_features.csv
Outputs: results/descriptives/section_overview.csv, results/descriptives/ratio_boxplot.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import MERGED_FEATURES_CSV, DESCRIPTIVES_DIR, SECTION_OVERVIEW_CSV, RATIO_BOXPLOT_PNG

# section: (number of items, maximum possible score) according to the X-PHI TQRI inventory
SECTIONS = {
    "transparency": (6, 10),
    "theoretical_background": (10, 10),
    "methods_general": (16, 16),
    "methods_questionnaire": (18, 13),
    "methods_non_questionnaire": (22, 19.5),  # without item nqmeasure11 (excluded)
    "results": (8, 11.5),
    "conclusions": (2, 4),
}

LABELS = {
    "transparency": "Transparency",
    "theoretical_background": "Theoretical\nBackground",
    "methods_general": "Methods\nGeneral",
    "methods_questionnaire": "Methods\nQuestionnaire",
    "results": "Results",
    "conclusions": "Conclusions",
    "methods_non_questionnaire": "Methods\nNon-Questionnaire",
}


def apa_boxplot(df):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
    })

    data = [df[f"{s}_ratio"].dropna() for s in SECTIONS]
    labels = [f"{LABELS[s]}\n(n = {len(x)})" for s, x in zip(SECTIONS, data)]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(
        data,
        widths=0.5,
        patch_artist=True,
        boxprops={"facecolor": "white", "edgecolor": "black"},
        medianprops={"color": "black", "linewidth": 1.5},
        whiskerprops={"color": "black"},
        capprops={"color": "black"},
        flierprops={"marker": "o", "markerfacecolor": "none",
                    "markeredgecolor": "black", "markersize": 4},
    )
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylabel("Ratio")
    ax.set_xlabel("Section")
    ax.set_ylim(-0.05, 1.05)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(RATIO_BOXPLOT_PNG, dpi=300)
    plt.close(fig)


def main():
    df = pd.read_csv(MERGED_FEATURES_CSV, keep_default_na=False, na_values=[""])

    rows = []
    for s, (n_questions, max_possible) in SECTIONS.items():
        score = df[f"{s}_score"].dropna()
        ratio = df[f"{s}_ratio"].dropna()
        rows.append({
            "section": s,
            "n articles": len(ratio),
            "n questions": n_questions,
            "max possible": max_possible,
            "score mean": score.mean(),
            "score sd": score.std(),
            "score min": score.min(),
            "score max": score.max(),
            "ratio mean": ratio.mean(),
            "ratio sd": ratio.std(),
            "ratio median": ratio.median(),
            "ratio min": ratio.min(),
            "ratio max": ratio.max(),
        })
    table = pd.DataFrame(rows).round(2)

    DESCRIPTIVES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(SECTION_OVERVIEW_CSV, index=False)

    apa_boxplot(df)
    tb = df["theoretical_background_ratio"].dropna()
    print(f"Theoretical background: {(tb == 1).mean():.1%} of articles at ratio = 1")


if __name__ == "__main__":
    main()
