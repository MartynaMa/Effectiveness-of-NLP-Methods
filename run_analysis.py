"""Run the analysis pipeline from the NLP tool outputs to all results reported in the thesis.

Steps run in thesis order; each step is a standalone script in src/ and can also be run
on its own. Preprocessing (GROBID, OCR, manual TEI correction, TEI -> text) and feature
extraction need the article texts, which are not distributed, and are therefore not
included here (see README).

Usage:
    python run_analysis.py                 # all steps
    python run_analysis.py --list          # show steps
    python run_analysis.py --from 6 --to 8 # a range of steps
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("src/features/combine_bins.py", []),
    ("src/features/merge_features.py", []),
    ("src/analysis/02_descriptives.py", []),
    ("src/analysis/03_feature_filtering.py", []),
    ("src/analysis/04_feature_redundancy.py", []),
    ("src/analysis/05_correlations.py", []),
    ("src/analysis/05_correlations.py", ["--before-filtering"]),
    ("src/analysis/06_model_comparison.py", ["--models", "Baseline", "Ridge", "ElasticNet", "SVR", "RandomForest", "GradientBoosting"]),
    ("src/analysis/07_model_comparison_tests.py", []),
    ("src/analysis/08_permutation_test.py", []),
    ("src/analysis/09_tools_regression.py", []),
    ("src/analysis/10_rfecv.py", []),
    ("src/analysis/11_forward_selection.py", []),
    ("src/analysis/12_shapley_tools.py", []),
    ("src/analysis/13_shapley_features.py", []),
    ("src/analysis/14_year_confound.py", []),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", type=int, default=1, help="first step number")
    parser.add_argument("--to", dest="end", type=int, default=len(STEPS), help="last step number")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    args = parser.parse_args()

    for number, (script, script_args) in enumerate(STEPS, start=1):
        label = " ".join([script, *script_args])
        if args.list:
            print(f"{number:2d}  {label}")
            continue
        if not args.start <= number <= args.end:
            continue
        print(f"[{number}/{len(STEPS)}] {label}", flush=True)
        started = time.time()
        subprocess.run([sys.executable, str(ROOT / script), *script_args], cwd=ROOT, check=True)
        print(f"        done in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
