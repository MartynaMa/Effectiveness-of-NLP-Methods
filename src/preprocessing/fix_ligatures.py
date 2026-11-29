"""Repair ligatures split by a space (fi/fl/ff/ffi/ffl/Th) in TEI files.

Helper used during manual correction of the GROBID output. Text in <body>,
<note>, <figure> and <table> is fixed; files are overwritten in place.
Word-initial splits (e.g. "fi eld") are merged only if the joined word is a
known English word according to wordfreq (Zipf frequency > 3.0).

Usage:
    python src/preprocessing/fix_ligatures.py FILE.tei.xml
    python src/preprocessing/fix_ligatures.py DIR          # all *.tei.xml, recursively
"""
import argparse
from pathlib import Path
import re

from lxml import etree as ET

try:
    from wordfreq import zipf_frequency
    _HAVE_WORDFREQ = True
except ImportError:
    _HAVE_WORDFREQ = False

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}

_MID = re.compile(r"(?<=[a-z])(ffi|ffl|ff|fi|fl) (?=[a-z])")
_TH = re.compile(r"\bTh (?=[a-z])")
_INITIAL = re.compile(r"\b(ffi|ffl|ff|fi|fl) ([a-z]{2,})\b")
_CAP = re.compile(r"\b([A-Z][a-z]*(?:ffi|ffl|ff|fi|fl)) ([a-z]{2,})\b")


def _is_word(w: str) -> bool:
    return _HAVE_WORDFREQ and zipf_frequency(w.lower(), "en") > 3.0


def _merge_initial(m):
    joined = m.group(1) + m.group(2)
    return joined if _is_word(joined) else m.group(0)


def fix_ligatures(text: str) -> str:
    if not text:
        return text
    while True:
        new = _TH.sub("Th", _MID.sub(r"\1", text))
        new = _INITIAL.sub(_merge_initial, new)
        new = _CAP.sub(r"\1\2", new)
        if new == text:
            return new
        text = new


def clean_tei(tei_path: Path) -> int:
    """Fix text in <body>, <note>, <figure>, <table>; return the number of changed fragments."""
    # recover=True also reads files with unclosed tags or a bare '<'
    parser = ET.XMLParser(recover=True, huge_tree=True)
    tree = ET.parse(str(tei_path), parser)
    root = tree.getroot()

    targets = (
        root.findall(".//tei:body", TEI_NS)
        + root.findall(".//tei:note", TEI_NS)
        + root.findall(".//tei:figure", TEI_NS)
        + root.findall(".//tei:table", TEI_NS)
    )

    count = 0
    for el in targets:
        for node in el.iter():
            if node.text:
                fixed = fix_ligatures(node.text)
                if fixed != node.text:
                    node.text = fixed
                    count += 1
            if node.tail:
                fixed = fix_ligatures(node.tail)
                if fixed != node.tail:
                    node.tail = fixed
                    count += 1

    tree.write(str(tei_path), encoding="utf-8", xml_declaration=True)
    return count


def main():
    parser = argparse.ArgumentParser(description="Repair split ligatures in TEI files (in place).")
    parser.add_argument("target", type=Path, help="a .tei.xml file or a directory")
    args = parser.parse_args()

    if not _HAVE_WORDFREQ:
        print("Warning: wordfreq not installed; word-initial ligatures (e.g. 'fi eld') "
              "will not be repaired. Install with: pip install wordfreq")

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
