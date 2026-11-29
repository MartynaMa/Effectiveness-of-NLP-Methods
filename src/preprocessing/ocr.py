"""OCR for PDFs that GROBID could not read directly (OCRmyPDF 16.10.4).

The PDFs listed in the thesis (Section 5.1) as requiring OCR were processed with
this function before conversion with GROBID.
Input:  data/raw/problematyczne_raw_pdfs/<bin>/<key>.pdf
Output: data/raw/problematyczne_pdfs_processed/<bin>/<key>.pdf

Usage:
    python src/preprocessing/ocr.py SRC.pdf DST.pdf
Requires the `ocrmypdf` command-line tool.
"""
import argparse
import subprocess
from pathlib import Path
from shutil import which


def ocr_pdf(src: Path, dst: Path) -> None:
    """Run OCR on src and save the searchable PDF to dst."""
    if not which("ocrmypdf"):
        raise RuntimeError("Install ocrmypdf first.")
    cmd = [
        "ocrmypdf",
        "--language", "eng",
        "--force-ocr",
        "--rotate-pages",
        "--deskew",
        "--optimize", "0",
        str(src), str(dst)
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"OCR failed for {src}:\n{res.stdout}")


def main():
    parser = argparse.ArgumentParser(description="Run OCRmyPDF on a single PDF.")
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    ocr_pdf(args.src, args.dst)


if __name__ == "__main__":
    main()
