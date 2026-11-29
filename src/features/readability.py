"""Readability features with py-readability-metrics 1.4.5.

Computes nine readability scores per article (Flesch Reading Ease,
Flesch-Kincaid Grade, Gunning Fog, Coleman-Liau, Dale-Chall, ARI,
Linsear Write, SMOG, Spache). A metric that fails for a text is left empty.

Input:  data/txt_poprawione/<bin>/*.txt
Output: data/NLP_tools/Readability/readability_results.csv

Usage:
    python src/features/readability.py [--txt-dir DIR] [--output FILE]
"""
import argparse
import sys
from pathlib import Path

import nltk
import pandas as pd
from readability import Readability

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import BINS, MIN_TEXT_LENGTH, READABILITY_RESULTS_CSV, TXT_CORRECTED_DIR


def extract_readability(filepath, bin_num=None):
    """Return a dict with the file name and readability metrics, or None if the file cannot be used."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()

        if len(text) < MIN_TEXT_LENGTH:
            print(f"{filepath.name}: text too short ({len(text)} chars), skipped")
            return None

        r = Readability(text)

        result = {
            'Filename': filepath.name,
            }

        metrics = {
            'Flesch_Reading_Ease': lambda: r.flesch().score,
            'Flesch_Kincaid_Grade': lambda: r.flesch_kincaid().score,
            'Gunning_Fog': lambda: r.gunning_fog().score,
            'Coleman_Liau': lambda: r.coleman_liau().score,
            'Dale_Chall': lambda: r.dale_chall().score,
            'ARI': lambda: r.ari().score,
            'Linsear_Write': lambda: r.linsear_write().score,
            'SMOG': lambda: r.smog().score,
            'Spache': lambda: r.spache().score
        }

        failed_metrics = []
        for metric_name, metric_func in metrics.items():
            try:
                result[metric_name] = metric_func()
            except Exception as e:
                result[metric_name] = None
                failed_metrics.append(metric_name)

        if failed_metrics:
            print(f"{filepath.name}: failed metrics: {', '.join(failed_metrics)}")

        return result

    except Exception as e:
        print(f"{filepath.name}: error reading file - {str(e)}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Compute readability metrics for all texts.")
    parser.add_argument("--txt-dir", type=Path, default=TXT_CORRECTED_DIR,
                        help="directory with <bin>/*.txt")
    parser.add_argument("--output", type=Path, default=READABILITY_RESULTS_CSV)
    args = parser.parse_args()

    nltk.download('punkt_tab', quiet=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)

    results = []
    successful = 0
    failed = 0
    failed_files = []

    for bin_num in BINS:
        bin_dir = args.txt_dir / bin_num

        if not bin_dir.exists():
            print(f"Bin {bin_num} directory not found: {bin_dir}")
            continue

        txt_files = list(bin_dir.glob('*.txt'))

        for txt_file in txt_files:
            result = extract_readability(txt_file, bin_num=bin_num)
            if result:
                results.append(result)
                successful += 1
            else:
                failed += 1
                failed_files.append(f"{bin_num}/{txt_file.name}")

    if results:
        df = pd.DataFrame(results)
        df.to_csv(args.output, index=False)

        print(f"Processed {successful} files, failed/skipped {failed}; saved {args.output}")
        if failed_files:
            print("Failed/skipped files:")
            for name in failed_files:
                print(f"- {name}")
    else:
        print("No results to save. Check the input files.")


if __name__ == "__main__":
    main()
