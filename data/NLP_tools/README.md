# NLP tool outputs

Five tools come from the Suite of Automatic Linguistic Analysis Tools (https://www.linguisticanalysistools.org). The readability formulas were computed with `src/features/readability.py`. The PNG file in each tool folder shows the settings used.

| Tool | Version | Measures | Indices extracted | Used in the analysis |
|---|---|---|---|---|
| SEANCE | 1.2.0 | sentiment, cognition, social order | 517 | the 20 component scores |
| TAALES | 2.2 | lexical sophistication | 265 | 265 |
| TAALED | 1.4.1 | lexical diversity | 38 | 38 |
| TAASSC | 1.3.8 | syntactic complexity and sophistication | 355 | 355 |
| TAACO | 2.1.3 | cohesion | 127 | 127 |
| Readability (py-readability-metrics) | 1.4.5 | readability | 9 | 9 |

This gives 814 features before filtering. Settings are described in Section 4.4 of the thesis.

## Files

```
SEANCE/  TAALES/  TAALED/  TAASSC/  TAACO/
    results_<bin>.csv                 tool output for bins 1-6, one row per text
    <TOOL>.png                        settings used
TAALES/
    results_<bin>_index_coverage.csv  share of words found in each index's database, per text
    coverage_means.csv                mean coverage of each index
    coverage_low_details.csv          mean, median, SD, min, max for the low-coverage indices
Readability/
    readability_results.csv           nine readability scores per text
merged_features.csv                   final matrix used by all analyses
```

The per-bin outputs contain 367 texts. Sixteen of them have no X-PHI TQRI scores (e.g. `Stainton2007-STAPAI`) and are dropped when the tools are merged with the scores.

TAALES index coverage is used in feature filtering: of two near-duplicate indices, the one with higher coverage is kept.

TAACO diagnostic files (tokenised texts with sentence and paragraph breaks) are not included because they contain the article text.

## `merged_features.csv`

351 rows (the final corpus) and 1,409 columns:
- `BIBTEXKEY`
- 97 outcome columns from `results_sections.csv`: `*_score` and `*_ratio` for the seven sections, and `*_points` for the 83 items
- all features, with the tool name as a suffix, e.g. `McD_CD_TAALES`, `Dale_Chall_Readability`, `politeness_component_SEANCE`

It is built by:

```bash
python src/features/combine_bins.py     # results_<bin>.csv -> <tool>_combined_results.csv
python src/features/merge_features.py   # all tools + scores -> merged_features.csv
```
