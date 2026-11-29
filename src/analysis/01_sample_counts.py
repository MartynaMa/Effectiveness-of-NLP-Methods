"""Number of cleaned and scored articles per publication bin (sample description, Table 3).

Counts the cleaned text files in each bin and how many of them have reporting-quality scores.

Inputs:  data/results_sections.csv, data/txt_poprawione/<bin>/*.txt (private article texts)
Output:  table printed to the console

Usage:   python src/analysis/01_sample_counts.py [--txt-dir DIR]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import BINS, RESULTS_SECTIONS_CSV, TXT_CORRECTED_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--txt-dir", type=Path, default=TXT_CORRECTED_DIR,
                        help="directory with the cleaned texts, one subfolder per bin")
    args = parser.parse_args()

    scored = pd.read_csv(RESULTS_SECTIONS_CSV, keep_default_na=False)
    scored_keys = set(scored["BIBTEXKEY"])

    rows = []
    for b in BINS:
        folder = Path(f"{args.txt_dir}/{b}")
        keys = {f.name.split(".")[0] for f in folder.glob("*.txt")}
        rows.append({
            "bin": b,
            "cleaned": len(keys),
            "cleaned_and_scored": len(keys & scored_keys),
        })

    print(pd.DataFrame(rows)[["bin", "cleaned", "cleaned_and_scored"]])


if __name__ == "__main__":
    main()
