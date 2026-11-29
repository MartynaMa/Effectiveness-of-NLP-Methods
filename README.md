# Automated Prediction of Methodological Reporting Quality

Master's thesis analyzing 176 experimental philosophy articles using computational linguistics.

## Overview

This project uses NLP tools to predict the quality of methodology sections in experimental philosophy papers. Features from 6 NLP tools are combined to predict reporting quality scores.

**Data**: 176 articles  
**Tools**: SEANCE, TAACO, TAALES, TAALED, TAASSC, Readability

## Quick Start

```bash
# Clone and setup
git clone https://github.com/MartynaMa/Magisterka_kod.git
cd Magisterka_kod
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Note**: NLP tool binaries (SEANCE, TAACO, TAALES, TAALED, TAASSC) are not included due to file size limits. See `requirements.txt` for installation instructions.

## Project Structure

```
Magisterka_kod/
├── data/                           # Input data and NLP results
│   ├── results_sections.csv       # Quality scores (target variables)
│   ├── raw/                        # Raw PDFs and TEI files
│   │   ├── raw_pdfs/              # Original articles
│   │   └── tei/                   # GROBID output
│   ├── tei_poprawione/            # Manually corrected TEI
│   ├── txt_poprawione/            # Final text files
│   └── NLP_tools/                 # NLP tool outputs
│       ├── merged_results_with_everything.csv
│       ├── SEANCE/
│       ├── TAACO/
│       ├── TAALES/
│       ├── TAALED/
│       ├── TAASSC/
│       └── Readability/
│
├── results/                        # Analysis outputs
│   ├── quick_overview/            # Feature filtering results
│   ├── regression_ratio_all_tools/ # Main regression results
│   └── SEANCE/                    # SEANCE-specific analyses
│
├── src/                            # Source code
│   ├── preprocessing/             # PDF → text pipeline
│   ├── NLP_tools_analysis/        # Feature selection & regression
│   └── SEANCE/                    # SEANCE exploratory analyses
│
├── config.py                       # Project paths
├── main.py                         # Preprocessing pipeline
└── requirements.txt
```

## Workflow (Simplified)

### 1. Preprocessing (PDF → Text)

Convert PDFs to TEI using GROBID (requires GROBID server) to clean TXT files.

Script: `src/preprocessing/`

Data:  `data/raw`, `data/tei_poprawione`, `data/txt_poprawione`, `data/results_sections.csv`

Look at main.py  - edit to uncomment preprocessing steps

Use `data/txt_poprawione/` for further analysis, as it was manually cleaned!

### 2. NLP Analysis

Generate linguistic features using multiple NLP tools and combine them.

Run external NLP tools on texts (see tool-specific documentation):
- SEANCE - sentiment/emotion
- TAACO - cohesion  
- TAALES - lexical sophistication
- TAALED - lexical diversity
- TAASSC - syntactic complexity

Scripts: `src/NLP_tools_analysis/`,  `src/SEANCE/`, `src/TAALES/`, `src/Readability/`

Data: `data/NLP_tools/`

### 3. Further Analysis

Perform feature selection, and build regression models to predict quality scores.

Scripts: `src/NLP_tools_analysis/`,  `src/SEANCE/`

Data: `results/`

## Documentation

Each directory contains a README with detailed information:
- `data/README.md` - Data structure
- `data/NLP_tools/README.md` - NLP tool outputs
- `src/README.md` - Source code overview
- `src/NLP_tools_analysis/README.md` - Analysis pipeline
- `src/SEANCE/README.md` - SEANCE-specific scripts
- `results/README.md` - Results interpretation
