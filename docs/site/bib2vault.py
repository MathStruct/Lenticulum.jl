#!/usr/bin/env python3
"""Render docs/src/refs.bib as the vault note vault/Bibliography.md.

One bibliography serves both outputs: the Documenter docs read refs.bib through
DocumenterCitations, and this script writes the same entries as an Obsidian note, so the
vault and the docs never disagree. Run from anywhere; docs/site/build.sh runs it before
every vault build.  Usage: bib2vault.py [refs.bib] [Bibliography.md]
"""
import re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIB = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "src" / "refs.bib"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "vault" / "Bibliography.md"


def entries(text):
    """Yield (type, key, fields) from a BibTeX file with brace-delimited values."""
    i = 0
    while (m := re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,").search(text, i)):
        typ, key, j, depth, fields = m.group(1).lower(), m.group(2), m.end(), 1, {}
        start = j
        while depth and j < len(text):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if depth:
            raise ValueError(f"{key}: unclosed entry (an unclosed field?)")
        body = text[start:j - 1]
        for f in re.finditer(r"(\w+)\s*=\s*\{", body):
            k, d, p = f.group(1).lower(), 1, f.end()
            while d and p < len(body):
                d += {"{": 1, "}": -1}.get(body[p], 0)
                p += 1
            if d:
                raise ValueError(f"{key}: unclosed {k} field")
            fields[k] = body[f.end():p - 1]
        yield typ, key, fields
        i = j


# LaTeX accent commands -> Unicode combining marks: {\"o} -> ö, {\c{S}} -> Ş, {\.I} -> İ, ...
ACCENTS = {'"': "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303", "=": "\u0304",
           ".": "\u0307", "u": "\u0306", "v": "\u030c", "H": "\u030b", "c": "\u0327", "k": "\u0328"}


def _accent(m):
    cmd, letter = m.group(1), m.group(2) or m.group(3)
    return unicodedata.normalize("NFC", letter + ACCENTS[cmd])


def clean(s):
    s = s.replace(r"\&", "&").replace("---", "—").replace("--", "–")
    s = re.sub(r"""\\([\"'`^~=.]|[uvHck](?=[{\s]))\s*(?:\{(\w)\}|(\w))""", _accent, s)
    s = re.sub(r"\\(ss|o|l|i)(?![A-Za-z])", lambda m: {"ss": "ß", "o": "ø", "l": "ł", "i": "ı"}[m.group(1)], s)
    return re.sub(r"\s+", " ", s.replace("{", "").replace("}", "")).strip()


def names(s):
    out = []
    for a in clean(s).split(" and "):
        last, _, first = a.partition(", ")
        out.append(f"{first} {last}".strip() if first else last)
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " & " + out[-1]


def render(typ, key, f):
    who = names(f["author"]) if "author" in f else (names(f["editor"]) + " (eds.)" if "editor" in f else "")
    parts = [f"**{who}**" if who else "", f"({f['year']})" if "year" in f else "", f"*{clean(f['title'])}*."]
    venue = f.get("journal") or f.get("booktitle") or f.get("school") or f.get("institution") or f.get("howpublished") or f.get("publisher")
    if venue:
        extra = ", ".join(x for x in (f.get("volume") and f"vol. {f['volume']}", f.get("number") and f"no. {f['number']}",
                                       f.get("pages") and f"pp. {clean(f['pages'])}") if x)
        parts.append(clean(venue) + (f", {extra}" if extra else "") + ".")
    links = []
    if "eprint" in f:
        links.append(f"[arXiv:{f['eprint']}](https://arxiv.org/abs/{f['eprint']})")
    if "doi" in f:
        links.append(f"[doi:{f['doi']}](https://doi.org/{f['doi']})")
    if "url" in f and not links:
        links.append(f"[link]({f['url']})")
    text = " ".join(p for p in parts if p) + (" " + " · ".join(links) if links else "")
    cites = CITED.get(key, [])
    if cites:
        shown = ", ".join(f"[[{c}]]" for c in cites[:6])
        text += f" (cited in {shown}{f' and {len(cites) - 6} more' if len(cites) > 6 else ''})"
    return text + f" `{key}` ^{key}"


def sortkey(item):
    typ, key, f = item
    who = clean(f.get("author") or f.get("editor") or f.get("title", ""))
    return (typ == "misc" and "howpublished" in f and f["howpublished"] == "Software", who.lower(), f.get("year", ""))


CITED = {}


def citations():
    """key -> sorted note names whose generated Bibliography line links to it (link_sources.py)."""
    found = {}
    files = list((ROOT / "vault").rglob("*.md")) + list((ROOT / "lib").glob("*/src/*.md"))
    # a translation (Factor Graphs.zh.md) cites what its original does
    files = [f for f in files if not re.search(r"\.(de|en|zh)$", f.stem)]
    # two notes can share a name (lib/Lenticulum.jl/src/gaussian.md and lib/Mycelium.jl/src/gaussian.md): link those
    # by their repository path, which Obsidian resolves and docs/site/build.sh maps onto the site
    stems = {}
    for f in files:
        stems[f.stem] = stems.get(f.stem, 0) + 1
    for f in files:
        if f.name == "Bibliography.md":
            continue
        name = f.stem if stems[f.stem] == 1 else f"{f.relative_to(ROOT).with_suffix('').as_posix()}|{f.stem}"
        for key in set(re.findall(r"\[\[Bibliography#\^([-_A-Za-z0-9]+)", f.read_text(encoding="utf-8"))):
            found.setdefault(key, []).append(name)
    return {k: sorted(v, key=lambda n: n.split("|")[-1].lower()) for k, v in found.items()}


def main():
    CITED.update(citations())
    items = sorted(entries(BIB.read_text(encoding="utf-8")), key=sortkey)
    papers = [render(*e) for e in items if not (e[2].get("howpublished") == "Software")]
    software = [render(*e) for e in items if e[2].get("howpublished") == "Software"]
    OUT.write_text(f"""#reference

> Every work cited in this vault, the implementation notes and the documentation's tutorials,
> in one list. Generated from `docs/src/refs.bib` by `docs/site/bib2vault.py`; edit the `.bib`
> file, not this note. The documentation renders the same file on its *References* page.

> Sources: the citations of the individual notes, with metadata checked against arXiv and Crossref.
>
> Theory (CT-ML wiki): [Home](https://mathstruct.org/CategoryTheory-ML-Wiki/)

The code in backticks is the BibTeX key, for citing in the documentation as `[key](@cite)`.
Notes link here through the "Bibliography:" line under their sources, generated by
`docs/site/link_sources.py`; each entry lists the notes that cite it.

## Papers and books ({len(papers)})

""" + "\n".join(f"- {p}" for p in papers) + f"""

## Software ({len(software)})

""" + "\n".join(f"- {s}" for s in software) + "\n\nRelated: [[Map of Content]], [[Start Here]]\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(papers)} papers, {len(software)} software)")


if __name__ == "__main__":
    main()
