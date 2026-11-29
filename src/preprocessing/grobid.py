"""Convert article PDFs to TEI XML with GROBID (version 0.8.2).

Sends every PDF in a directory to a running GROBID server
(processFulltextDocument, with header and citation consolidation) and saves
one <key>.tei.xml file per PDF.

Input:  data/raw/raw_pdfs/<bin>/*.pdf
Output: data/raw/tei/<bin>/*.tei.xml

Usage:
    python src/preprocessing/grobid.py                      # all bins
    python src/preprocessing/grobid.py --input-dir DIR --output-dir DIR
Requires a GROBID server at GROBID_URL (config.py).
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import BINS, GROBID_THREADS, GROBID_URL, RAW_PDFS_DIR, RAW_TEI_DIR


def run_grobid(input_dir: Path, output_dir: Path, grobid_url: str, threads: int = 2):
    """Send all PDFs in input_dir (non-recursive) to GROBID and save TEI XML in output_dir."""
    pdfs = sorted(Path(input_dir).glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {input_dir}")
        return

    def _one_file(pdf_path: Path):
        with pdf_path.open("rb") as f:
            r = requests.post(
                f"{grobid_url}/api/processFulltextDocument",
                files={"input": (pdf_path.name, f, "application/pdf")},
                data={
                    "consolidateHeader": "1",
                    "consolidateCitations": "1",
                    "generateIDs": "1",
                },
                timeout=600,
            )
        r.raise_for_status()
        out = output_dir / (pdf_path.stem + ".tei.xml")
        out.write_text(r.text, encoding="utf-8")
        return out

    with ThreadPoolExecutor(max_workers=threads) as ex:
        futures = {ex.submit(_one_file, p): p for p in pdfs}
        for fut in as_completed(futures):
            p = futures[fut]
            try:
                out = fut.result()
            except Exception as e:
                print(f"ERROR: {p.name}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Convert PDFs to TEI XML with GROBID.")
    parser.add_argument("--input-dir", type=Path, help="directory with PDFs (default: all bins)")
    parser.add_argument("--output-dir", type=Path, help="directory for TEI files")
    args = parser.parse_args()

    if args.input_dir:
        pairs = [(args.input_dir, args.output_dir or args.input_dir)]
    else:
        pairs = [(RAW_PDFS_DIR / b, RAW_TEI_DIR / b) for b in BINS]

    for input_dir, output_dir in pairs:
        output_dir.mkdir(parents=True, exist_ok=True)
        run_grobid(input_dir, output_dir, GROBID_URL, GROBID_THREADS)


if __name__ == "__main__":
    main()
