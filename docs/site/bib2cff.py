#!/usr/bin/env python3
"""Write docs/src/refs.bib into CITATION.cff as its `references:` section.

The bibliography of the tutorials, notes and vault is the reference list of the software's
citation metadata, so GitHub's "Cite this repository" and the Zenodo archive list the same
works as the documentation. Everything in CITATION.cff from the line `references:` on is
regenerated; everything above it is left alone.  Usage: bib2cff.py [refs.bib] [CITATION.cff]
"""
import json, re, sys
from pathlib import Path

from bib2vault import entries, clean

ROOT = Path(__file__).resolve().parents[2]
BIB = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "src" / "refs.bib"
CFF = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "CITATION.cff"

TYPES = {"article": "article", "inproceedings": "conference-paper", "book": "book",
         "incollection": "generic", "mastersthesis": "thesis", "phdthesis": "thesis",
         "techreport": "report", "misc": "generic"}


def q(s):
    """A YAML scalar: JSON strings are valid YAML double-quoted strings."""
    return json.dumps(s, ensure_ascii=False)


def _split_top(s, sep):
    """Split `s` at `sep` (None: runs of whitespace) outside braces, as BibTeX reads a name."""
    out, depth, cur, i = [], 0, "", 0
    while i < len(s):
        c = s[i]
        depth += {"{": 1, "}": -1}.get(c, 0)
        if depth == 0 and (c.isspace() if sep is None else s.startswith(sep, i)):
            out.append(cur)
            cur = ""
            i += 1 if sep is None else len(sep)
            continue
        cur += c
        i += 1
    out.append(cur)
    return [p.strip() for p in out if p.strip()] if sep is None else [p.strip() for p in out]


def _braced_whole(a):
    """Whether `a` is one brace group from its first character to its last."""
    if not (a.startswith("{") and a.endswith("}")):
        return False
    depth = 0
    for i, c in enumerate(a):
        depth += {"{": 1, "}": -1}.get(c, 0)
        if depth == 0 and i < len(a) - 1:
            return False
    return True


def persons(field):
    out = []
    for a in _split_top(field, " and "):
        if _braced_whole(a):                                     # {Organisation Name}
            out.append({"name": clean(a)})
            continue
        parts = _split_top(a, ",")[:3] if "," in a else [a]
        suffix = ""
        if len(parts) == 1:
            words = _split_top(a, None)
            # a lowercase word outside braces starts the family name (von, de la)
            start = next((i for i, word in enumerate(words[:-1])
                          if not word.startswith("{") and clean(word)[:1].islower()), len(words) - 1)
            first, last = " ".join(words[:start]), " ".join(words[start:])
        else:
            last, first = parts[0], parts[-1]
            if len(parts) == 3:
                suffix = clean(parts[1])
        person = {"family-names": clean(last)}
        if first.strip():
            person["given-names"] = clean(first)
        if suffix:
            person["name-suffix"] = suffix
        out.append(person)
    return out


def reference(typ, key, f):
    software = f.get("howpublished") == "Software"
    lines = [f"  - type: {'software' if software else TYPES.get(typ, 'generic')}",
             f"    title: {q(clean(f['title']))}"]
    if "author" in f:
        who = persons(f["author"])
    elif "editor" in f:
        who = persons(f["editor"])
    else:   # software without a listed author: credit the project, from the repository URL
        m = re.search(r"github\.com/([^/]+)/", f.get("url", ""))
        who = [{"name": (m.group(1) if m else clean(f["title"]).split(":")[0]) + " contributors"}]
    lines.append("    authors:")
    for p in who:
        first = True
        for k, v in p.items():
            lines.append(f"      {'- ' if first else '  '}{k}: {q(v)}")
            first = False
    if "editor" in f and "author" in f:
        lines.append("    editors:")
        for p in persons(f["editor"]):
            first = True
            for k, v in p.items():
                lines.append(f"      {'- ' if first else '  '}{k}: {q(v)}")
                first = False
    if "year" in f and f["year"].isdigit():
        lines.append(f"    year: {int(f['year'])}")
    if "journal" in f:
        lines.append(f"    journal: {q(clean(f['journal']))}")
    if "booktitle" in f:
        lines.append(f"    collection-title: {q(clean(f['booktitle']))}")
    if "volume" in f:
        lines.append(f"    volume: {q(clean(f['volume']))}")
    if "number" in f:
        lines.append(f"    issue: {q(clean(f['number']))}")
    if "pages" in f:
        a, _, b = clean(f["pages"]).replace("–", "-").replace("—", "-").partition("-")
        lines.append(f"    start: {q(a.strip())}")
        if b.strip():
            lines.append(f"    end: {q(b.strip())}")
    if "publisher" in f:
        lines.append(f"    publisher:\n      name: {q(clean(f['publisher']))}")
    if "school" in f or "institution" in f:
        lines.append(f"    institution:\n      name: {q(clean(f.get('school') or f['institution']))}")
    if typ in ("mastersthesis", "phdthesis"):
        lines.append(f"    thesis-type: {q('Master' if typ == 'mastersthesis' else 'PhD')}")
    if "doi" in f:
        lines.append(f"    doi: {q(f['doi'])}")
    if "eprint" in f:
        lines.append(f"    url: {q('https://arxiv.org/abs/' + f['eprint'])}")
    elif "url" in f:
        lines.append(f"    url: {q(f['url'])}")
    return "\n".join(lines)


def main():
    head = CFF.read_text(encoding="utf-8")
    head = head.split("\nreferences:", 1)[0].rstrip() + "\n"
    refs = [reference(*e) for e in entries(BIB.read_text(encoding="utf-8"))]
    note = ("# Generated from docs/src/refs.bib by docs/site/bib2cff.py: the works cited in the\n"
            "# tutorials, implementation notes and theory vault. Edit the .bib file, not this list.\n")
    while head.endswith(note):                 # the note from earlier runs, written above `references:`
        head = head[: -len(note)].rstrip() + "\n"
    CFF.write_text(head + note + "references:\n" + "\n".join(refs) + "\n", encoding="utf-8")
    print(f"wrote {len(refs)} references into {CFF}")


if __name__ == "__main__":
    main()
