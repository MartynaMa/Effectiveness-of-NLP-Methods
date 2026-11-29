"""SHA-256 manifest of the article files used in the study.

The article texts are copyrighted and are not distributed with this repository.
The manifest lists every scored article (bibliographic data, DOI, corpus status)
together with SHA-256 checksums of each processing stage, so that the exact files
used can be identified and independently obtained copies can be checked.

Hashed files (raw bytes, no normalisation; blank = file not available):
    sha256_pdf          original PDF                      (data/raw/raw_pdfs)
    sha256_tei_grobid   GROBID output                      (data/raw/tei)
    sha256_tei          manually corrected TEI             (data/tei_poprawione)
    sha256_txt          plain text used for feature extraction (data/txt_poprawione)

Corpus status:
    included        in the final corpus (feature matrix)
    excluded        processed with GROBID but excluded from the final corpus
    not_processed   scored, but not processed

Usage:
    python src/preprocessing/article_manifest.py build [--data-dir DIR] [--pdf-dir DIR ...]
    python src/preprocessing/article_manifest.py verify DIR

`build` requires the private article files. `verify` hashes every file under DIR
and matches it to the manifest by content, so file names do not matter.
Publisher PDFs often embed download-specific watermarks, so an independently
downloaded PDF may legitimately differ from the hashed one.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import ARTICLES_MANIFEST_CSV, DATA_DIR, MERGED_FEATURES_CSV, RESULTS_SECTIONS_CSV

FILE_SOURCES = {
    "sha256_pdf": ("raw/raw_pdfs", ".pdf"),
    "sha256_tei_grobid": ("raw/tei", ".tei.xml"),
    "sha256_tei": ("tei_poprawione", ".tei.xml"),
    "sha256_txt": ("txt_poprawione", ".txt"),
}
METADATA_COLUMNS = {
    "BIBTEXKEY": "BIBTEXKEY",
    "bin": "bin",
    "DATE": "year",
    "AUTHOR": "author",
    "TITLE": "title",
    "journal_title_canonical": "journal",
    "source_doi": "doi",
}


def sha256(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_files(directory, suffix):
    """Map article key -> file path, searching all bin subfolders."""
    index = {}
    for path in sorted(Path(directory).rglob(f"*{suffix}")):
        key = path.name[: -len(suffix)]
        if key in index:
            raise ValueError(f"Duplicate file for {key}: {index[key]} and {path}")
        index[key] = path
    return index


def index_nonempty(directories, suffix):
    """Like index_files, over several directories in priority order, skipping 0-byte files."""
    index = {}
    for directory in directories:
        for key, path in index_files(directory, suffix).items():
            if key not in index and path.stat().st_size > 0:
                index[key] = path
    return index


def hash_column(keys, files):
    """SHA-256 per article; missing files are left blank."""
    return [sha256(files[k]) if k in files else "" for k in keys]


def build(data_dir, pdf_dirs=()):
    scores = pd.read_csv(RESULTS_SECTIONS_CSV, keep_default_na=False)
    final_keys = set(pd.read_csv(MERGED_FEATURES_CSV, usecols=["BIBTEXKEY"])["BIBTEXKEY"])

    manifest = scores[list(METADATA_COLUMNS)].rename(columns=METADATA_COLUMNS)
    manifest["doi"] = manifest["doi"].replace({"NA": ""})

    for column, (subdir, suffix) in FILE_SOURCES.items():
        directories = [data_dir / subdir]
        if column == "sha256_pdf":
            directories += list(pdf_dirs)
        files = index_nonempty(directories, suffix)
        manifest[column] = hash_column(manifest["BIBTEXKEY"], files)

    manifest.insert(2, "status", "not_processed")
    manifest.loc[manifest["sha256_tei_grobid"] != "", "status"] = "excluded"
    manifest.loc[manifest["BIBTEXKEY"].isin(final_keys), "status"] = "included"

    missing = final_keys - set(manifest["BIBTEXKEY"])
    if missing:
        raise ValueError(f"Articles in the feature matrix without scores: {sorted(missing)}")

    manifest = manifest.sort_values(["bin", "BIBTEXKEY"])
    manifest.to_csv(ARTICLES_MANIFEST_CSV, index=False)
    print(f"Saved {ARTICLES_MANIFEST_CSV} ({manifest['status'].value_counts().to_dict()})")


def verify(directory):
    manifest = pd.read_csv(ARTICLES_MANIFEST_CSV, keep_default_na=False)
    known = {}
    for column in FILE_SOURCES:
        for key, digest in zip(manifest["BIBTEXKEY"], manifest[column]):
            if digest:
                known[digest] = (key, column)

    rows = []
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        key, column = known.get(sha256(path), ("", ""))
        rows.append({"file": str(path), "BIBTEXKEY": key, "matched": column})
    report = pd.DataFrame(rows, columns=["file", "BIBTEXKEY", "matched"])
    print(report.to_string(index=False))
    print(f"\n{(report['matched'] != '').sum()} of {len(report)} files match the manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build", help="compute the manifest from the article files")
    build_parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                              help="directory containing raw/, tei_poprawione/ and txt_poprawione/")
    build_parser.add_argument("--pdf-dir", type=Path, nargs="+", default=[],
                              help="additional PDF locations, used when a PDF is missing or empty in "
                                   "DATA_DIR/raw/raw_pdfs")
    verify_parser = sub.add_parser("verify", help="check local files against the manifest")
    verify_parser.add_argument("directory", type=Path)
    args = parser.parse_args()

    if args.command == "build":
        build(args.data_dir, args.pdf_dir)
    else:
        verify(args.directory)


if __name__ == "__main__":
    main()
