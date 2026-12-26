# Documentation and references

**Implementation notes.** Something new in `lib/*/src/x.jl` gets or extends `x.md` beside it:
the theory, the implementation, what it does not do, and the difficulties met on the way.
Numbers in a note come from a script in the repository (an example, a benchmark, a test).

**Notes in the vault.** A tag line, a summary in a blockquote, then `> Sources:` (papers with
exact theorem numbers, then `code:`) and `> Theory (CT-ML wiki):`. Display math has its `$$`
fences on their own lines (the build refuses truncating blocks); write `t_{\min}`, not `t_\min`,
for KaTeX. Wikilinks resolve by note name.

**Checking notes.** `python3 docs/site/check_notes.py` lists wikilinks without a target, file paths in
notes that do not exist, and source files without a note. It resolves escaped aliases
in tables and skips known wikilink examples.

**Citations.** Add the work to `docs/src/refs.bib` first, with metadata checked against arXiv or
Crossref. Then:

```sh
python3 docs/site/link_sources.py   # adds the "Bibliography:" line under each note's sources
python3 docs/site/bib2vault.py      # vault/Bibliography.md
python3 docs/site/bib2cff.py        # the references of CITATION.cff
python3 docs/site/zenodo.py         # .zenodo.json, from CITATION.cff and contributors.toml
```

`link_sources.py` keeps every existing `> Bibliography:` link whose key is still in `refs.bib`
(LP-004). So when you remove a citation from a note's sources, delete its link from that note's
Bibliography line by hand. Check `git diff` after running the scripts as usual.

**Docs.** `julia --project=docs docs/make.jl` runs the tutorials and builds the site (Node ≥ 22.18);
`docs/site/build.sh` builds it without Julia, the tutorials without their results, and `docs/site/build.sh --serve` serves it at
`http://localhost:8080` with live reload, rendered exactly as the website renders it (icosahedrite,
KaTeX, the TikZ diagrams); Obsidian's rendering differs in places. Both builds must pass.
The engine reads Documenter's syntax in `docs/src/` and names exported names without a docstring.
