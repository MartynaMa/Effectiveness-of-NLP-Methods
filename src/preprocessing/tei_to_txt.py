"""Convert manually corrected TEI files to the plain text used for feature extraction.

Writes the article title, abstract, body (headings, paragraphs, notes,
figures and tables in reading order) and annex, then collapses runs of
more than two newlines.

Input:  data/tei_poprawione/<bin>/<key>.tei.xml
Output: data/txt_poprawione/<bin>/<key>.txt

Usage:
    python src/preprocessing/tei_to_txt.py                   # all bins
    python src/preprocessing/tei_to_txt.py --bin 6 --key Meyer2022-MEYFNC-2
    python src/preprocessing/tei_to_txt.py --input-dir DIR --output-dir DIR
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import BINS, TEI_CORRECTED_DIR, TXT_CORRECTED_DIR

ns = {'tei': 'http://www.tei-c.org/ns/1.0'}


def extract_text(elem):
    return ''.join(elem.itertext())


def format_table(table_elem):
    """Format a table as one comma-separated line per row."""
    rows = []
    for row in table_elem.findall('.//tei:row', ns):
        cells = [extract_text(c) for c in row.findall('.//tei:cell', ns)]
        rows.append(', '.join(cells))
    return '\n'.join(rows)


def process_body(elem, out):
    """Write body elements recursively, in order of occurrence."""
    for child in elem:
        tag = child.tag.split('}')[-1]

        if tag == 'head':
            out.write(f'\n{extract_text(child)}\n\n')

        elif tag == 'p':
            out.write(f'{extract_text(child)}\n\n')

        elif tag == 'note':
            out.write(f'\n{extract_text(child)}\n')
            continue

        elif tag == 'figure':
            fig_type = child.attrib.get('type', 'figure')
            fig_head = child.find('./tei:head', ns)
            fig_desc = child.find('./tei:figDesc', ns)
            fig_table = child.find('./tei:table', ns)

            out.write(f'\n[FIGURE - {fig_type.upper()}]\n')
            if fig_head is not None:
                out.write(f'HEAD: {extract_text(fig_head)}\n')
            if fig_desc is not None:
                out.write(f'DESCRIPTION: {extract_text(fig_desc)}\n')

            if fig_table is not None:
                out.write('TABLE:\n')
                out.write(f'{format_table(fig_table)}\n')

            continue

        elif tag == 'table':
            out.write(f'\n[TABLE]\n{extract_text(child)}\n')
            continue

        process_body(child, out)


def tei_to_txt(input_path, output_path):
    tree = ET.parse(input_path)
    root = tree.getroot()

    with open(output_path, 'w', encoding='utf-8') as out:
        title = root.find('.//tei:titleStmt/tei:title[@level="a"][@type="main"]', ns)
        if title is not None:
            out.write(f'{extract_text(title)}\n')

        abstract = root.find('.//tei:abstract', ns)
        if abstract is not None:
            out.write(f'{extract_text(abstract)}\n')

        body = root.find('.//tei:text/tei:body', ns)
        if body is not None:
            process_body(body, out)

        annex = root.find('.//tei:back/tei:div[@type="annex"]', ns)
        if annex is not None:
            out.write('\n')
            process_body(annex, out)

    with open(output_path, 'r', encoding='utf-8') as f:
        content = f.read()

    content = re.sub(r'\n{3,}', '\n\n', content)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)


def main():
    parser = argparse.ArgumentParser(description="Convert corrected TEI files to plain text.")
    parser.add_argument("--input-dir", type=Path, default=TEI_CORRECTED_DIR,
                        help="directory with <bin>/<key>.tei.xml")
    parser.add_argument("--output-dir", type=Path, default=TXT_CORRECTED_DIR,
                        help="directory for <bin>/<key>.txt")
    parser.add_argument("--bin", help="convert a single bin (with --key: a single article)")
    parser.add_argument("--key", help="article key (requires --bin)")
    args = parser.parse_args()
    if args.key and not args.bin:
        parser.error("--key requires --bin")

    n = 0
    for b in ([args.bin] if args.bin else BINS):
        pattern = f"{args.key}.tei.xml" if args.key else "*.tei.xml"
        out_dir = args.output_dir / b
        out_dir.mkdir(parents=True, exist_ok=True)
        for tei in sorted((args.input_dir / b).glob(pattern)):
            tei_to_txt(tei, out_dir / tei.name.replace(".tei.xml", ".txt"))
            n += 1
    print(f"Converted {n} files to {args.output_dir}")


if __name__ == "__main__":
    main()
