# Results

Outputs of `src/analysis/`. Each folder corresponds to one script. Section names in the files: `transparency`, `theoretical_background`, `methods_general`, `methods_questionnaire`, `results`, `conclusions` (with the suffix `_ratio` in the modelling outputs). R² values are means over the 15 outer folds unless stated otherwise.

## `descriptives/` – `02_descriptives.py`
- `section_overview.csv`: number of articles and items, maximum score, and statistics of the raw and ratio scores per section (Table 4)
- `ratio_boxplot.png`: distribution of the ratio scores (Figure 1)

## `feature_filtering/` – `03_feature_filtering.py`
- `features_filtered.csv`: outcomes, the 325 features that passed both filters, and the unused SEANCE core indices; the analyses also drop two duplicate length measures, which gives 323
- `filtering_summary.csv`: number of features per tool at each step (Table 5)
- `dropped_constant.csv`: features removed by the variance filter (Appendix Table B1)
- `dropped_correlated.csv`: every pair removed by the correlation filter, with ρ and TAALES coverage
- `kept_with_dropped.csv`: each retained feature with the features it replaced (Appendix Table B2)

## `feature_redundancy/` – `04_feature_redundancy.py`
- `redundancy_summary.csv`: share of features with a partner at |ρ| ≥ .5 / .7 / .8 (Section 5.11), pair statistics, groups of similar features, principal components
- `redundancy_features.csv`: the most similar other feature for each feature
- `redundancy_groups.csv`: groups of similar features (complete linkage at |ρ| ≥ .7 and ≥ .5)

## `correlations/` – `05_correlations.py`
- `correlations_all.csv`: ρ, p and Benjamini-Hochberg p for every feature and section
- `correlations_summary.csv`: number of significant features and the strongest one per section (Table 7)
- `correlations_top10.csv`: ten strongest features per section (Appendix Table C1, "after")
- `correlations_best_per_tool.csv`: strongest feature of each tool per section
- `*_before_filtering.csv`: the same before filtering (803 features; Appendix Table C1, "before")

Tables 6 and 8 are counts and selections from `correlations_all.csv`.

## `model_comparison/` – `06_model_comparison.py`, `07_model_comparison_tests.py`
- `tuning_results.csv`: R², RMSE and MAE (mean and SD over folds) per model and section (Table 9)
- `tuning_r2_pivot.csv`: R² per model and section in one table
- `tuning_fold_scores.csv`: R² in each fold
- `tuning_fold_params.csv`, `fold_params_summary.csv`: hyperparameters selected in each fold (Appendix Table D1)
- `tuning_final_params.csv`: hyperparameters tuned on the full data (descriptive only)
- `ridge_summary.csv`: Ridge performance and reduction of RMSE and MAE relative to the baseline (Table 10)
- `model_vs_ridge.csv`: each model vs Ridge, corrected resampled t-test with Holm correction (Section 5.6)
- `model_mean_r2.csv`: mean R² of each model over all six sections

## `permutation_test/` – `08_permutation_test.py`
- `permutation_test.csv`: observed R², null distribution summary, p and Holm-corrected p per section (Section 5.7)
- `permutation_null_distributions.csv`: R² of all 1,000 permutations

## `tools_regression/` – `09_tools_regression.py`
- `tools_single.csv`: R² of each tool alone, unique contribution and permutation test with Holm correction over 36 tests (Table 11)
- `tools_combinations.csv`: R² of all 63 combinations of tools
- `tools_best_by_size.csv`: best combination for each number of tools (Table 12)

## `rfecv/` – `10_rfecv.py`
- `rfecv_results.csv`, `rfecv_pivot.csv`: R² of the "max" and "1se" variants (Table 13)
- `rfecv_fold_scores.csv`: R² and number of selected features in each fold
- `rfecv_curves.csv`: inner R² as a function of the number of features
- `rfecv_feature_frequency.csv`: how often each feature was selected across folds
- `rfecv_final_features.csv`, `rfecv_final_params.csv`: selection on the full data (descriptive only)

## `forward_selection/` – `11_forward_selection.py`
- `forward_curve.csv`: R² for k = 1-50 features, per method and section (Table 14)
- `forward_curve.png` / `.pdf`: Figure 2
- `forward_thresholds.csv`: best k, maximum R², and the k needed for 50/75/90% of the full-model R²
- `forward_path.csv`: order of features chosen on the full data
- `forward_step_margins.csv`: margin between the winner and the runner-up at each step
- `forward_first_candidates.csv`: R² of every single-feature candidate and how often it was chosen first (Section 5.10)
- `forward_stability.csv`: how often features appeared among the first 5 and 10 across folds

## `shapley_decomposition/` – `12_shapley_tools.py`, `13_shapley_features.py`
- `decomposition_tools.csv`: Shapley value and share of each tool (Table 15)
- `decomposition_features.csv`: Shapley value and share of each feature for k = 20, 30 and 40 (Table 16, Appendix Table E1)
- `decomposition_features_summary.csv`: R² of the k features vs all features, overlap of the top features between k values
- `decomposition_feature_groups.csv`: summed shares of groups of similar features (k = 30)

The features in `13` are chosen on the full data, so these R² values are optimistic. Only the ranking within a section is interpreted.

## `year_confound/` – `14_year_confound.py`
- `confound_r2.csv`: correlation of year with each section score, and R² of year alone, features alone, and year plus features (Appendix Table F1)
- `features_year_correlations.csv`: correlation of each feature with year and with text length (Appendix Table F2; Bonferroni threshold p < .05 / 323)
