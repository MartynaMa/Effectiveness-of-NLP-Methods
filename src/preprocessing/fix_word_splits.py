"""Merge words split by a space or hyphen in TEI files ("co operate", "dic-tators").

Helper used during manual correction of the GROBID output. Two parts are
joined only if the result is a known English word according to wordfreq
(Zipf frequency > 3.0, i.e. rare but real words). Text in <body>, <note>,
<figure> and <table> is fixed; files are overwritten in place.

Usage:
    python src/preprocessing/fix_word_splits.py FILE.tei.xml
    python src/preprocessing/fix_word_splits.py DIR        # all *.tei.xml, recursively
"""
import argparse
from pathlib import Path
import re

from lxml import etree as ET
from wordfreq import zipf_frequency

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}


def is_english_word(word: str) -> bool:
    return zipf_frequency(word.lower(), "en") > 3.0


def fix_word_splits(text: str) -> str:
    """Fix split words like 'co operate', 'dic-tators', 'jus- tify'."""
    if not text:
        return text

    # spaces inside words
    text = re.sub(
        r"\b([A-Za-z]{2,})\s+([A-Za-z]{2,})\b",
        lambda m: m.group(1) + m.group(2)
        if is_english_word(m.group(1) + m.group(2))
        else m.group(0),
        text,
    )

    # hyphens or soft hyphens
    text = re.sub(
        r"\b([A-Za-z]{2,})[-\u00AD]\s*([A-Za-z]{2,})\b",
        lambda m: m.group(1) + m.group(2)
        if is_english_word(m.group(1) + m.group(2))
        else m.group(0),
        text,
    )

    return text


def clean_tei(tei_path: Path):
    """Fix text in <body>, <note>, <figure>, <table>; return the number of changed fragments."""
    parser = ET.XMLParser(recover=True, huge_tree=True)
    tree = ET.parse(str(tei_path), parser)
    root = tree.getroot()

    targets = root.findall(".//tei:body", TEI_NS) \
            + root.findall(".//tei:note", TEI_NS) \
            + root.findall(".//tei:figure", TEI_NS) \
            + root.findall(".//tei:table", TEI_NS)

    count = 0
    for el in targets:
        for node in el.iter():
            if node.text:
                fixed = fix_word_splits(node.text)
                if fixed != node.text:
                    node.text = fixed
                    count += 1
            if node.tail:
                fixed = fix_word_splits(node.tail)
                if fixed != node.tail:
                    node.tail = fixed
                    count += 1

    tree.write(str(tei_path), encoding="utf-8", xml_declaration=True)
    return count


def main():
    parser = argparse.ArgumentParser(description="Merge split words in TEI files (in place).")
    parser.add_argument("target", type=Path, help="a .tei.xml file or a directory")
    args = parser.parse_args()

    target = args.target
    if target.is_dir():
        files = sorted(target.rglob("*.tei.xml"))
    else:
        files = [target]

    if not files:
        raise SystemExit(f"No .tei.xml files found in {target}")

    for f in files:
        try:
            n = clean_tei(f)
            print(f"{f.name}: {n} fragments fixed")
        except Exception as e:
            print(f"ERROR: {f.name}: {e}")


if __name__ == "__main__":
    main()
