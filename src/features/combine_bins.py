"""Combine the per-bin outputs of each NLP tool into one file per tool.

Input:  data/NLP_tools/<TOOL>/results_<bin>.csv (bins 1-6)
Output: data/NLP_tools/<TOOL>/<tool>_combined_results.csv

Usage:  python src/features/combine_bins.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import BINS, NLP_TOOLS_DIR

TOOLS = ["SEANCE", "TAALES", "TAALED", "TAASSC", "TAACO"]


def main():
    for tool in TOOLS:
        tool_dir = NLP_TOOLS_DIR / tool
        combined = pd.concat([pd.read_csv(tool_dir / f"results_{b}.csv") for b in BINS],
                             ignore_index=True)
        out = tool_dir / f"{tool.lower()}_combined_results.csv"
        combined.to_csv(out, index=False)
        print(f"Saved {out} ({len(combined)} texts)")


if __name__ == "__main__":
    main()