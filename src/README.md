# Source Code

This directory contains all source code for the thesis project.

## Structure

```
src/
├── preprocessing/          # PDF processing and text extraction
├── NLP_tools_analysis/     # Data merging, feature selection, and modeling on NLP tool outputs
├── Readability/            # Readability metrics calculation
├── SEANCE/                 # SEANCE-specific analysis scripts
└── TAALES/                 # TAALES-specific analysis scripts
```

## Modules

### Preprocessing (`preprocessing/`)

This directory contains scripts for converting raw PDF files into clean text files ready for NLP analysis.

**Scripts**:
- `grobid_runner.py` - Runs GROBID to convert PDFs to TEI XML (prerequisites: GROBID server running on localhost:8070)
- `tei_parser.py` - Parses TEI XML to extract plain text
- `ocr.py` - OCR processing for problematic PDFs
- `poprawianie_tei/` - Scripts for correcting/cleaning TEI files manually

**TEI Structure Parsed**:
- `<body>` - Main article content
- `<div>` - Sections
- `<p>` - Paragraphs
- `<head>` - Section headers
- `<table>` - Tables (formatted as text)
- `<formula>` - Mathematical formulas

**Workflow**:
1. Run GROBID on `data/raw/raw_pdfs/` → generates `data/raw/tei/`
2. Handle problematic PDFs with OCR 
2. Manual corrections with help from `data/tei_poprawione/`
3. Parse TEI → extract text to `data/txt_poprawione/`


### NLP Tools Analysis (`NLP_tools_analysis/`)

Scripts for merging NLP tool outputs, feature selection, and building predictive models.

**Data Processing**:
- `merge_results.py` - Merges results from individual tool bins (1-4)
- `merge_everything.py` - Combines all tool outputs into single dataset
- `quick_overview.py` - Generate feature statistics and filters features based on variance and correlation.

**Feature Selection**:
- `RFE_cleaned.py` - Recursive Feature Elimination with cross-validation on cleaned data
- `RFE_uncleaned.py` - Recursive Feature Elimination with cross-validation on raw features

**Modeling**:
- `regression_ratio_all_tools.py` - Train and compare regression models
- `methods_general_ratio_tool_specific.py` - 3-phase RFECV analysis to find the best NLP tool(s) for predicting `methods_general_ratio` (single target only).

See `NLP_tools_analysis/README.md` for detailed documentation.

### Readability (`Readability/`)

Script for calculating readability metrics on processed text files.

`readabilty.py` - Main readability calculation script for all bins
- Calculates 9 standard readability metrics using the `py-readability-metrics` library. 


### SEANCE Analysis (`SEANCE/`)

Additional analysis scripts specific to SEANCE output (sentiment and emotion features).

**Files**:
- `merge_questions+components.py` - Merge SEANCE components with questionnaire items
- `merge_score_ratio+components.py` - Merge SEANCE with overall scores and ratios
- `merge_score_ratio+all.py` - Merge all SEANCE features with targets
- `regresja_questions+components.py` - Regression on individual questionnaire items
- `regresja_score_ratio+all.py` - Regression on overall scores and ratios
- `regresja_score_ration+components.py` - Regression on score  ratios with components
- `klasyfikacja_questions+components.py` - Classification experiments
- `korelacja.py` - Correlation analysis

See `src/SEANCE/README.md` for detailed documentation.


### TAALES Analysis (`TAALES/`)

Additional analysis script specific to TAALES output.

- `converge_checking.py` - Checks LSA convergence and index coverage

### Coverage Analysis Output

#### `coverage_means.csv`

Mean coverage across all 176 texts for each index.

**Use**:
- Identify generally reliable indices
- Compare similar indices (e.g., different frequency databases)

#### `coverage_low_details.csv`

Detailed statistics for indices with mean coverage <75%.

**Use**:
- Understand variability in low-coverage indices
- Decide whether to exclude from analysis
- Identify texts with particularly low coverage


## Execution Order

### Full Pipeline

1. **Preprocessing**:
   - src/preprocessing/
2. **NLP Analysis**:
   - Run individual NLP tools
3. **Data Merging**:
4. **Feature overview and filtering**:
   - src/NLP_tools_analysis/quick_overview.py
5. **Feature selection**:
   - src/NLP_tools_analysis/RFE_cleaned.py
   - or  src/NLP_tools_analysis/RFE_uncleaned.py
6. **Modeling**:
   - src/NLP_tools_analysis/regression_ratio_all_tools.py
7. **Tool-specific analysis**:
   - src/SEANCE/
   - python src/TAALES/converge_checking.py
