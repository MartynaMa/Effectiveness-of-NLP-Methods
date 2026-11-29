# Source code

Each script lists its inputs, outputs and usage in its docstring. Paths come from `config.py`.

## `preprocessing/` – from PDFs to text

These scripts need the private article files (see the main README).

| Script | What it does |
|---|---|
| `grobid.py` | Sends the PDFs to a GROBID 0.8.2 server and saves the TEI XML (`data/raw/raw_pdfs/<bin>/` -> `data/raw/tei/<bin>/`) |
| `ocr.py` | Runs OCRmyPDF on PDFs that GROBID could not read directly (5 articles, Section 5.1) |
| `fix_ligatures.py` | Repairs split ligatures (e.g. "fi eld") in TEI files; a helper for the manual correction |
| `fix_word_splits.py` | Joins words split by a space or hyphen (e.g. "co operate"); a helper for the manual correction |
| `tei_to_txt.py` | Converts the corrected TEI files to plain text (`data/tei_poprawione/` -> `data/txt_poprawione/`) |
| `article_manifest.py` | `build`: writes `data/articles_manifest.csv` with SHA-256 checksums; `verify DIR`: checks your own files against it |

The order used: GROBID (OCR first if needed) -> manual correction of the TEI files, helped by `fix_ligatures.py` and `fix_word_splits.py` -> `tei_to_txt.py` -> NLP tools.

## `features/` – linguistic features

| Script | What it does |
|---|---|
| `readability.py` | Computes nine readability formulas with py-readability-metrics 1.4.5 |
| `combine_bins.py` | Joins the per-bin outputs of a tool (`results_<bin>.csv`) into `<tool>_combined_results.csv` |
| `merge_features.py` | Merges all tools with the section scores into `data/NLP_tools/merged_features.csv` |

SEANCE, TAALES, TAALED, TAASSC and TAACO are desktop applications run by hand on `data/txt_poprawione/<bin>/`. Their settings are shown in the PNG files in `data/NLP_tools/<tool>/`.

## `analysis/` – analyses reported in the thesis

The numbering follows the order of the thesis. `run_analysis.py` runs steps 02-14.

Shared settings in the analysis scripts:
- features: all filtered features except `nwords_TAASSC` and `basic_ncontent_tokens_TAALED` (duplicates of `Word Count_TAALES`), and only the 20 component scores from SEANCE
- outcomes: all `*_ratio` columns except `methods_non_questionnaire_ratio`
- folds: `RepeatedKFold(5, 3, random_state=42)`
- Ridge: `RidgeCV` with 27 alphas from 0.01 to ~31,600 (leave-one-out)
