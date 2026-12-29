# The vault as a website

The Obsidian vault is rendered to a static site with [icosahedrite](https://github.com/MathStruct/Icosahedrite),
the engine all MathStruct sites share,
and is the **front page** of the project's site, [mathstruct.org/Lenticulum.jl](https://mathstruct.org/Lenticulum.jl/);
the API documentation and the tutorials are part of it, under `api/dev/`.

| branch | vault | API docs |
|---|---|---|
| `master` | `<site>/` | `<site>/api/dev/` |
| `dev-danielb` (the maintainer's branch: the preview) | `<site>/preview/` | `<site>/preview/api/dev/` |

`docs/make.jl` runs the tutorials and then `build.sh`; the Docs workflow deploys the result with
`deploy_vault.sh`. The site shows `master`; the API docs of the releases until November 2026, which
Documenter.jl built, stay at `<site>/api/<tag>/`, and later releases have theirs in the repository
at their tag. A root deploy also rewrites `dev/`, the
site's address until October 2026, as redirect stubs to the new addresses (`redirects.py`). Notes
that moved inside the vault (the refactor of November 2026) get a stub at their old address, at the
root, under `dev/vault/` and in the preview (`redirects_moved.py`, from the table `moved.tsv`;
when a note moves again, add a row).

## Building locally

```sh
docs/site/build.sh             # builds into docs/vault-build/
docs/site/build.sh --serve     # live preview at http://localhost:8080
```

Needs git, Python ≥ 3.11 (the metadata generator uses `tomllib`), and Node ≥ 22.18. The first run clones the engine into `docs/quartz/`
(gitignored) and installs its dependencies. By default builds follow the engine's `main`. Set
`ICOSAHEDRITE_REF=<sha>` to pin a commit. Each build prints the full engine commit it uses,
including offline builds and builds with `ICOSAHEDRITE_DIR`. The build writes the
bibliography note into the staged content, not into `vault/`; new TikZ renders still go to
`docs/site/.tikz-cache/`, to be committed.
`ICOSAHEDRITE_DIR=<your checkout of MathStruct/Icosahedrite>` builds with that checkout instead, to try a
change to the engine on this vault before pushing it. `julia --project=docs docs/make.jl` runs
the tutorials first; without it they are shown without what their code prints and draws.

## How it is put together

| file | is |
|---|---|
| `site.config.ts` | our options: title, address, dates, comments, where the code is, the bibliography |
| `.tikz-cache/` | the rendered TikZ diagrams, keyed by content hash — **committed** |
| `stage_api.py`, `redirects_api.py` | put `docs/src` and the tutorials into the staged vault; redirects at Documenter's addresses, `api/dev/<page>/` |
| `.example-cache/` | what the examples in `docs/src` gave — **committed** |
| `redirects.py`, `redirects_moved.py`, `moved.tsv` | redirect stubs at the site's old addresses (written by `deploy_vault.sh`) |
| `build.sh` | fetches the engine, stages the vault, lints it, builds |
| `bib2vault.py`, `bib2cff.py`, `zenodo.py`, `link_sources.py` | the bibliography note, `CITATION.cff`'s references and `.zenodo.json`, all from `docs/src/refs.bib` (and `contributors.toml`), and the Bibliography line under each note |

The vault is the whole repository, so the notes live in three places — `vault/`, the
`*.md` beside Julia sources under `lib/*/src/` and `lib/*/ext/`. The engine wants one directory, so the script
copies them together. Wikilinks resolve by basename, exactly as in Obsidian, so the staged
directory structure only affects breadcrumbs.

A translation is a file beside the English note, `Factor Graphs.zh.md` or `Factor Graphs.de.md`; `title:` in its
frontmatter is its title. It is not in the explorer, the search or the graph: a reader chooses the language at the
upper right of a page, and the site remembers it. A note without that translation is shown in English. In a translation, wikilinks
use the English names and lead to the translations that exist. `README.zh-CN.md` is staged as `README.zh.md`.
The addresses the Chinese notes had until December 2026, `zh/…`, are `aliases:` in their frontmatter.

## The API documentation

`docs/src/` is written in Documenter.jl's syntax, which the engine reads: `@autodocs` is a list of the
documented names with their first sentences, each leading to the page with its docstring; `@docs`, `@index`,
`[…](@ref)`, `[…](@id …)`, `[…](@cite)`, `!!! note` and ``` ``math`` ``` work as before, `@eval` does not. Notes
can be linked as in the vault, `[[Map of Content]]`. The build warns of exported names without a docstring
and of references that lead nowhere. ```` ```@example ```` blocks are run by the build if Julia is there and
the code they depend on changed (`examples` in `site.config.ts`); commit `.example-cache/` then.

## Names lead to their code

A function named in a note, `` `combine` ``, is a link to a page with its docstring and its line on
GitHub; if several functions or Lean definitions have the name, to a list of them. The engine reads
the sources named under `code` in `site.config.ts`. Nothing is to be written in the notes. Lean names that
are ordinary words (`map`, `copy`) become links only if the same paragraph or table row names the
Lean file. A name that should never be a link goes into `plain: ["…"]` there. A renamed function's old page
goes with the next build.

## Each Lean file has a page

`lean/Lenticulum/SmallBounds.lean` is shown at `code/lean/Lenticulum/SmallBounds`: its texts (`/-! … -/`), its
declarations in order, each with docstring and statement, and its imports. The first title is the page's.
`` `SmallBounds.lean` `` in a note leads there, `` `SmallBounds.lean:42` `` to the line on GitHub;
`` `vault/…/Note.md` `` in a file's text leads to that note.

## Statements lead to their Lean proofs

The table of *Formal Verification in Lean* is read too (`formalizations: true` in its frontmatter). Each
row is shown, with what differs, after the theorem that it links to by id
(`[[Mixture Belief#^prop-merge\|Mixture Belief]]`), else in a list at the end of the note that it links to, and
on the page of each Lean declaration that it names. "The same" at the start of a row is the note of the
last row that links to one. A Lean name that does not exist is a warning of the build.

## TikZ

The engine renders ```` ```tikz ```` blocks (the Obsidian Inline TikZ format:
`\usepackage` lines, then `\begin{document} … \end{document}`) with
[`node-tikzjax`](https://www.npmjs.com/package/node-tikzjax), each with a dark-mode variant
whose colours are remapped, and caches the SVG under its content hash in `.tikz-cache/`.
Because the cache is committed, a fresh clone — and CI — only renders diagrams that are new or
changed. A block that fails to compile is emitted as its source in a `<pre class="tikz-error">`
and the failure is printed at build time; it does not break the build.

## The one thing to know about `$$`

Obsidian accepts a display-math block written as

```
$$a = b
c = d$$
```

remark-math (what the engine uses) does not: it reads the first line as an unclosed fence and
**silently drops everything after it from the page**. Thirty notes were being truncated this
way before it was caught. `build.sh` now refuses to build if the pattern is present. Put the
fences on their own lines:

```
$$
a = b
c = d
$$
```

## What does not render

- **`meta/`** is excluded — local working material, not tracked in git and not vault content.
- `lib/*/README.md` are excluded to keep `[[README]]` unambiguous (it means the root one).

## Portability check

Run `python3 docs/site/check_portability.py` to check docs/vault tooling and workflow
steps for known GNU-only commands and Bash 4 features. The Docs workflow runs this
check before setting up Julia or Node, together with Bash syntax checks. The guard
includes positive and negative examples to check its patterns. It is a static check,
not a substitute for running the build on macOS.
