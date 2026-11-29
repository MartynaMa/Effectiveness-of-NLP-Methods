# Data

## Files in this repository

| File | Contents |
|---|---|
| `results_sections.csv` | X-PHI TQRI coding of the 383 scored articles (Maćkiewicz et al., 2025): bibliographic data, the coded answer to each item, points per item (`*_points`), and the raw score (`*_score`), maximum score (`*_max_score`) and ratio score (`*_ratio`) of each of the seven sections |
| `articles_manifest.csv` | One row per scored article: key, bin, corpus status, year, authors, title, journal, DOI, and SHA-256 checksums of the PDF, GROBID TEI, corrected TEI and final text |
| `NLP_tools/` | Outputs of the six feature extraction tools and the merged feature matrix (see `NLP_tools/README.md`) |

Articles are identified by `BIBTEXKEY` (e.g. `White2015-WHIEPI-5`), which is also the file name at every processing stage.

**Bins** are the publication periods used for sampling: 1 = 2007-2009, 2 = 2010-2012, 3 = 2013-2015, 4 = 2016-2018, 5 = 2019-2021, 6 = 2022-2024.

**Corpus status** in the manifest:
- `included` (351): in the final corpus
- `excluded` (8): converted with GROBID, but the conversion errors could not be reliably corrected
- `not_processed` (24): scored but not processed because of time constraints (12 in bin 5, 12 in bin 6)

## Files not in this repository

The article files are copyrighted and listed in `.gitignore`. The scripts expect them in these locations:

```
data/raw/raw_pdfs/<bin>/<key>.pdf                     original PDFs
data/raw/problematyczne_raw_pdfs/<bin>/<key>.pdf      PDFs that needed OCR
data/raw/problematyczne_pdfs_processed/<bin>/<key>.pdf   the same PDFs after OCR
data/raw/tei/<bin>/<key>.tei.xml                      GROBID output
data/tei_poprawione/<bin>/<key>.tei.xml               manually corrected TEI
data/txt_poprawione/<bin>/<key>.txt                   final texts used for feature extraction
```

## Checking your own copies

Get the articles using the DOIs in `articles_manifest.csv`, then run:

```bash
python src/preprocessing/article_manifest.py verify path/to/your/files
```

Files are matched by content, so their names do not matter. Publisher PDFs often contain download-specific watermarks, so a PDF you downloaded yourself may not match even if it is the same article.

## Processing pipeline

1. PDF -> TEI: `src/preprocessing/grobid.py` (OCR first with `src/preprocessing/ocr.py` where needed)
2. Manual correction of the TEI files in `tei_poprawione/` (helpers: `fix_ligatures.py`, `fix_word_splits.py`)
3. TEI -> text: `src/preprocessing/tei_to_txt.py`
4. Feature extraction on `txt_poprawione/` (see `NLP_tools/README.md`)
5. Merging with the scores: `src/features/combine_bins.py`, `src/features/merge_features.py`
