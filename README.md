# Effectiveness of NLP Methods in Assessing the Quality of Experimental Research Reporting

Code and data for the master's thesis by Martyna Maciejewska (University of Warsaw, Faculty of Psychology, 2026; supervisor: Bartosz Maćkiewicz, PhD).

The thesis tests whether interpretable linguistic features of experimental philosophy articles predict the quality of their reporting, as scored with the X-PHI Transparency and Quality of Reporting Inventory (X-PHI TQRI; Maćkiewicz et al., 2025).

- **Articles:** 383 scored articles (2007-2024), of which 351 were analysed
- **Features:** 814 features from six tools (SEANCE, TAALES, TAALED, TAASSC, TAACO, readability formulas), reduced to 323 by filtering
- **Outcomes:** ratio scores of six inventory sections (Methods Non-Questionnaire was excluded, n = 28)
- **Models:** Ridge regression (main model), ElasticNet, SVR, Random Forest and Gradient Boosting, all with nested cross-validation

## Article texts are not included

The articles are copyrighted, so the PDFs, GROBID TEI files and cleaned texts are not in this repository. `data/articles_manifest.csv` lists every scored article with its bibliographic data, DOI, corpus status and the SHA-256 checksum of each processing stage. This lets you check copies you obtained yourself (see `data/README.md`).

Everything from the NLP tool outputs onwards is included and can be rerun.

## Setup

Python 3.12.7:

```bash
git clone https://github.com/MartynaMa/Effectiveness-of-NLP-Methods.git
cd Effectiveness-of-NLP-Methods
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The external tools are installed separately (versions are listed in `requirements.txt`): GROBID 0.8.2, OCRmyPDF 16.10.4, and SEANCE, TAALES, TAALED, TAASSC and TAACO from https://www.linguisticanalysistools.org. They are only needed to redo preprocessing and feature extraction.

## Running the analysis

```bash
python run_analysis.py --list      # show the steps
python run_analysis.py --from 3    # all analyses, starting from the included data/NLP_tools/merged_features.csv
python run_analysis.py             # also rebuild merged_features.csv from the per-bin tool outputs
```

Each step is a standalone script in `src/` and can also be run on its own. The model comparison, permutation tests, RFECV, forward selection and Shapley decomposition are the slowest steps.

`run_analysis.py` runs all models; run on its own, `06_model_comparison.py` computes only Ridge. To recompute every model in Table 9 separately:

```bash
python src/analysis/06_model_comparison.py --models Baseline Ridge ElasticNet SVR RandomForest GradientBoosting
```

All randomised procedures use the seed 42. Every model is evaluated on the same 15 outer folds (5-fold cross-validation repeated 3 times).

## Where each thesis result comes from

| Thesis | Script | Output |
|---|---|---|
| Table 3, Appendix A1 (sample) | `01_sample_counts.py`* | `data/articles_manifest.csv` |
| Table 4, Figure 1 (section scores) | `02_descriptives.py` | `results/descriptives/` |
| Table 5, Appendix B (feature filtering) | `03_feature_filtering.py` | `results/feature_filtering/` |
| 5.11 (redundancy: 86% / 57% / 32%) | `04_feature_redundancy.py` | `results/feature_redundancy/` |
| Tables 6-8, Appendix C (correlations) | `05_correlations.py` | `results/correlations/` |
| Tables 9-10, Appendix D (model comparison) | `06_model_comparison.py`, `07_model_comparison_tests.py` | `results/model_comparison/` |
| 5.7 (permutation test) | `08_permutation_test.py` | `results/permutation_test/` |
| Tables 11-12 (individual tools) | `09_tools_regression.py` | `results/tools_regression/` |
| Table 13 (RFECV) | `10_rfecv.py` | `results/rfecv/` |
| Table 14, Figure 2 (forward and top-k selection) | `11_forward_selection.py` | `results/forward_selection/` |
| Table 15 (Shapley values of tools) | `12_shapley_tools.py` | `results/shapley_decomposition/` |
| Table 16, Appendix E (Shapley values of features) | `13_shapley_features.py` | `results/shapley_decomposition/` |
| Appendix F (publication year) | `14_year_confound.py` | `results/year_confound/` |

\* needs the private article texts; it is not part of `run_analysis.py`.

## Repository structure

```
├── config.py              # all paths and shared constants
├── run_analysis.py        # runs the analysis steps in thesis order
├── requirements.txt
├── data/                  # scores, article manifest, NLP tool outputs (see data/README.md)
├── src/
│   ├── preprocessing/     # PDF -> TEI -> text, article manifest
│   ├── features/          # readability features, merging the tool outputs
│   └── analysis/          # 01-14: the analyses reported in the thesis
└── results/               # outputs of src/analysis (see results/README.md)
```

More details: `src/README.md`, `data/README.md`, `data/NLP_tools/README.md`, `results/README.md`.
