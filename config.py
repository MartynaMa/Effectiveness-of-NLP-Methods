from pathlib import Path

# GROBID
GROBID_URL = "http://localhost:8070"
GROBID_THREADS = 2

# Project structure
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# Constants
BINS = ['1', '2', '3', '4', '5', '6']
MIN_TEXT_LENGTH = 100

# Article files (copyrighted, not distributed; see data/articles_manifest.csv)
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_PDFS_DIR = RAW_DATA_DIR / "raw_pdfs"
OCR_INPUT_DIR = RAW_DATA_DIR / "problematyczne_raw_pdfs"
OCR_OUTPUT_DIR = RAW_DATA_DIR / "problematyczne_pdfs_processed"
RAW_TEI_DIR = RAW_DATA_DIR / "tei"
TEI_CORRECTED_DIR = DATA_DIR / "tei_poprawione"
TXT_CORRECTED_DIR = DATA_DIR / "txt_poprawione"
ARTICLES_MANIFEST_CSV = DATA_DIR / "articles_manifest.csv"

# Reporting-quality scores (X-PHI TQRI)
RESULTS_SECTIONS_CSV = DATA_DIR / "results_sections.csv"

# NLP tool outputs
NLP_TOOLS_DIR = DATA_DIR / "NLP_tools"
SEANCE_DIR = NLP_TOOLS_DIR / "SEANCE"
TAACO_DIR = NLP_TOOLS_DIR / "TAACO"
TAALES_DIR = NLP_TOOLS_DIR / "TAALES"
TAALED_DIR = NLP_TOOLS_DIR / "TAALED"
TAASSC_DIR = NLP_TOOLS_DIR / "TAASSC"
READABILITY_DIR = NLP_TOOLS_DIR / "Readability"
SEANCE_COMBINED_CSV = SEANCE_DIR / "seance_combined_results.csv"
TAACO_COMBINED_CSV = TAACO_DIR / "taaco_combined_results.csv"
TAALES_COMBINED_CSV = TAALES_DIR / "taales_combined_results.csv"
TAALED_COMBINED_CSV = TAALED_DIR / "taaled_combined_results.csv"
TAASSC_COMBINED_CSV = TAASSC_DIR / "taassc_combined_results.csv"
READABILITY_RESULTS_CSV = READABILITY_DIR / "readability_results.csv"
MERGED_FEATURES_CSV = NLP_TOOLS_DIR / "merged_features.csv"

# 01-02 Sample and descriptive statistics
DESCRIPTIVES_DIR = RESULTS_DIR / "descriptives"
SECTION_OVERVIEW_CSV = DESCRIPTIVES_DIR / "section_overview.csv"
RATIO_BOXPLOT_PNG = DESCRIPTIVES_DIR / "ratio_boxplot.png"

# 03 Feature filtering
FEATURE_FILTERING_DIR = RESULTS_DIR / "feature_filtering"
FEATURES_FILTERED_CSV = FEATURE_FILTERING_DIR / "features_filtered.csv"
DROPPED_CONSTANT_CSV = FEATURE_FILTERING_DIR / "dropped_constant.csv"
DROPPED_CORRELATED_CSV = FEATURE_FILTERING_DIR / "dropped_correlated.csv"
FILTERING_SUMMARY_CSV = FEATURE_FILTERING_DIR / "filtering_summary.csv"
KEPT_WITH_DROPPED_CSV = FEATURE_FILTERING_DIR / "kept_with_dropped.csv"

# 04 Feature redundancy
FEATURE_REDUNDANCY_DIR = RESULTS_DIR / "feature_redundancy"

# 05 Correlations
CORRELATIONS_DIR = RESULTS_DIR / "correlations"
CORRELATIONS_ALL_CSV = CORRELATIONS_DIR / "correlations_all.csv"
CORRELATIONS_TOP_CSV = CORRELATIONS_DIR / "correlations_top10.csv"
CORRELATIONS_SUMMARY_CSV = CORRELATIONS_DIR / "correlations_summary.csv"
CORRELATIONS_BEST_PER_TOOL_CSV = CORRELATIONS_DIR / "correlations_best_per_tool.csv"

# 06-07 Model comparison (nested cross-validation)
MODEL_COMPARISON_DIR = RESULTS_DIR / "model_comparison"
MODEL_COMPARISON_CSV = MODEL_COMPARISON_DIR / "tuning_results.csv"
MODEL_COMPARISON_PIVOT_CSV = MODEL_COMPARISON_DIR / "tuning_r2_pivot.csv"
MODEL_COMPARISON_FINAL_PARAMS_CSV = MODEL_COMPARISON_DIR / "tuning_final_params.csv"
MODEL_COMPARISON_FOLD_SCORES_CSV = MODEL_COMPARISON_DIR / "tuning_fold_scores.csv"

# 08 Permutation test
PERMUTATION_TEST_DIR = RESULTS_DIR / "permutation_test"
PERMUTATION_TEST_CSV = PERMUTATION_TEST_DIR / "permutation_test.csv"
PERMUTATION_NULL_CSV = PERMUTATION_TEST_DIR / "permutation_null_distributions.csv"

# 09 Individual tools and their combinations
TOOLS_REGRESSION_DIR = RESULTS_DIR / "tools_regression"
TOOLS_REGRESSION_SINGLE_CSV = TOOLS_REGRESSION_DIR / "tools_single.csv"
TOOLS_REGRESSION_COMBOS_CSV = TOOLS_REGRESSION_DIR / "tools_combinations.csv"
TOOLS_REGRESSION_BEST_BY_SIZE_CSV = TOOLS_REGRESSION_DIR / "tools_best_by_size.csv"

# 10 RFECV
RFECV_DIR = RESULTS_DIR / "rfecv"

# 11 Forward and top-k selection
FORWARD_DIR = RESULTS_DIR / "forward_selection"

# 12-13 Shapley decomposition of cross-validated R²
SHAPLEY_DIR = RESULTS_DIR / "shapley_decomposition"

# 14 Publication year (post-hoc)
YEAR_CONFOUND_DIR = RESULTS_DIR / "year_confound"
YEAR_CONFOUND_R2_CSV = YEAR_CONFOUND_DIR / "confound_r2.csv"
YEAR_CONFOUND_FEATURES_CSV = YEAR_CONFOUND_DIR / "features_year_correlations.csv"
