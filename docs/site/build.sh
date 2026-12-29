#!/usr/bin/env bash
# Build the Obsidian vault into a static site with icosahedrite,
# with the API documentation and the tutorials (docs/src, docs/literate) under api/dev/.
#
#   docs/site/build.sh               # -> docs/vault-build/
#   docs/site/build.sh --serve       # local preview on http://localhost:8080
#
# Layout:
#   docs/site/site.config.ts        our options   (committed)
#   docs/site/.tikz-cache/          rendered TikZ diagrams (committed)
#   docs/quartz/                    the engine (gitignored; cloned on first run)
#   docs/quartz/content/            staged copy of the vault (regenerated every run; inside the
#                                   checkout, as it was for Quartz)
#   docs/vault-build/               output — deployed as the site's front page by
#                                   docs/site/deploy_vault.sh (preview builds: <site>/preview/)
#
# Environment (set by docs/make.jl): VAULT_BASEURL (default mathstruct.org/Lenticulum.jl),
# VAULT_COMMENTS (0: no threads).
#
# The vault is the whole repository (see "vault/Start Here.md"), but its notes live in two places:
# vault/ and the *.md files beside each lib/*/src/*.jl. The engine wants one content
# directory, so this script stages them together. Wikilinks resolve by basename ("shortest"),
# exactly as Obsidian does, so the staged directory structure is only for breadcrumbs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
QUARTZ="$ROOT/docs/quartz"
OUT="${VAULT_OUT:-$ROOT/docs/vault-build}"
API_URL="https://${VAULT_BASEURL:-mathstruct.org/Lenticulum.jl}/api/dev/"
SERVE=0
[[ "${1:-}" == "--serve" ]] && SERVE=1

# --- 1. the engine, icosahedrite --------------------------------------------------------
# The engine all MathStruct sites share (TikZ with dark-mode variants, tabs, Typst, ...):
# https://github.com/MathStruct/Icosahedrite. It is cloned into docs/quartz/
# (gitignored) and follows main by default. Pin a commit with ICOSAHEDRITE_REF=<sha>.
# ICOSAHEDRITE_DIR=<your checkout of it> builds with that checkout as it is, to try out a change
# to the engine.
ICOSAHEDRITE_REF="${ICOSAHEDRITE_REF:-main}"
if [[ -n "${ICOSAHEDRITE_DIR:-}" ]]; then
  QUARTZ="$ICOSAHEDRITE_DIR"
else
  # an older checkout of stock Quartz is replaced
  if [[ -d "$QUARTZ" && ! -f "$QUARTZ/mathstruct/site.sh" ]]; then rm -rf "$QUARTZ"; fi
  [[ -d "$QUARTZ/.git" ]] || git clone -q --depth 1 https://github.com/MathStruct/Icosahedrite.git "$QUARTZ"
  # a checkout of the earlier engine, MathStruct/quartz, moves to this one
  git -C "$QUARTZ" remote set-url origin https://github.com/MathStruct/Icosahedrite.git
  if git -C "$QUARTZ" fetch -q --depth 1 origin "$ICOSAHEDRITE_REF"; then
    git -C "$QUARTZ" checkout -q -f --detach FETCH_HEAD
  else
    echo ">> offline: building with docs/quartz as it is"
  fi
fi
ENGINE_COMMIT="$(git -C "$QUARTZ" rev-parse --verify -q HEAD 2>/dev/null || echo unknown)"
echo ">> engine commit: $ENGINE_COMMIT"
# docs/site/ holds our site.config.ts and .tikz-cache/ (committed: the
# rendered diagrams, keyed by content hash, so CI only renders new ones); mathstruct/site.sh
# puts them in place. A preview build (docs/make.jl off master) sets VAULT_BASEURL, which
# site.config.ts reads.

# --- 3. stage the vault ----------------------------------------------------------
CONTENT="$QUARTZ/content"
rm -rf "$CONTENT"
mkdir -p "$CONTENT"

# Stage the theory notes and regenerate the site bibliography in the staged tree.
cp -r "$ROOT/vault/." "$CONTENT/"
python3 "$HERE/bib2vault.py" "$ROOT/docs/src/refs.bib" "$CONTENT/Bibliography.md" > /dev/null
python3 "$HERE/stage_api.py" "$CONTENT"

# the implementation notes that sit beside the Julia source
for pkg in "$ROOT"/lib/*/; do
  name="$(basename "$pkg")"
  for dir in src ext; do
    if compgen -G "$pkg/$dir/*.md" > /dev/null; then
      mkdir -p "$CONTENT/lib/$name"
      cp "$pkg/$dir/"*.md "$CONTENT/lib/$name/"
    fi
  done
done

# A link written with its repository path, [[lib/<package>/src/<note>|…]] (needed where two notes
# share a name, e.g. the two gaussian.md), points at lib/<package>/<note> on the site, where the
# implementation notes are staged without src/.
find "$CONTENT" -name '*.md' | while IFS= read -r note; do
  if grep -Eq '\[\[lib/[^]/|#]*/(src|ext)/' "$note"; then
    sed -E 's@\[\[lib/([^]/|#]*)/(src|ext)/@[[lib/\1/@g' "$note" > "$note.tmp"
    mv "$note.tmp" "$note"
  fi
done

# the root-level note the vault links to as [[README]].
# It is written for GitHub, so its repo-relative links are rewritten for the site:
# any vault/<path>.md link becomes a site-relative link (the engine slugs spaces to hyphens),
# and links to other files in the repository go to GitHub.
# README.zh-CN.md, as GitHub names it, is its Chinese translation, README.zh.md for the engine.
python3 - "$ROOT" "$CONTENT" <<'PYTHON'
import re
import sys
from pathlib import Path

def target(match):
    url = match[1]
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:|//", url):
        return match[0]
    if url.startswith("vault/") and url.endswith(".md"):
        url = url[len("vault/"):-len(".md")]
    elif url.startswith("docs/src/assets/"):
        url = "https://raw.githubusercontent.com/MathStruct/Lenticulum.jl/master/" + url
    elif url.startswith(("docs/", "meta/")) or url in ("CITATION.cff", "README.md"):
        url = "https://github.com/MathStruct/Lenticulum.jl/blob/master/" + url
    if not url.startswith("https://"):
        url = url.replace("%20", "-")
    return f"]({url})"

root, content = map(Path, sys.argv[1:])
for source, staged in (("README.md", "README.md"), ("README.zh-CN.md", "README.zh.md")):
    if (root / source).exists():
        text = (root / source).read_text(encoding="utf-8")
        (content / staged).write_text(re.sub(r"\]\(([^()\s]+)\)", target, text), encoding="utf-8")
PYTHON

# the site's front page
cat > "$CONTENT/index.md" <<'MD'
---
title: Lenticulum — theory vault
---

[Lenticulum.jl](https://github.com/MathStruct/Lenticulum.jl) learns **relations instead of
functions**: a model of a joint space $Z = X \times Y \times U$ that decides at query time which
coordinates are inputs $X$, outputs $Y$ and latents $U$. This vault holds the mathematics, the
papers, the design decisions and the record of what does not work yet. The library is built
around three uses; start with the one you came for.

## A. Gaussian factor graphs

Smoothing and state estimation on linear-Gaussian graphs, as in GTSAM, with factors that can be
learned. Every factor is a joint model whose conditioning direction is chosen per query; message
passing is Bayesian inversion of each factor; on a tree the results are exact and tested against
the dense solve.

1. [[Factor Graphs]] and [[Everything is a Factor]]: the setting
2. [[Beliefs]]: what flows along the edges
3. [[The Linear Gaussian Chain]]: the case where everything is exact
4. [[Messages are Inversions]] and [[Bethe Free Energy]]: inference and its objective
5. [[Loopy Message Passing]]: what changes on a loop

## B. Relation learners

A trained denoiser defines a vector field whose stable roots are a relation. Inference is root
finding with the inputs clamped; the backward pass is the implicit function theorem, one adjoint
solve. The networks are small, and any Lux model with any AD backend works.

1. [[Implicit Learners]]: what learning a relation means
2. [[Implicit Diffusion Learners]]: a diffusion model as a relation; the residual field and its bias
3. [[Backpropagation through Implicit Inference]]: the adjoint
4. [[Universal Approximation for Implicit Diffusion Learners]]: what the learner can represent
5. [[Open Problems in Implicit Diffusion Learning]]: what does not work yet

Or start with code: the [tutorials](@API@tutorials/01_circle) (also Jupyter notebooks).

## C. Structure and regimes

Mixtures of linear relations, regimes with their own coefficients and noise, hierarchical
models, and the search for the structure itself, by expectation maximisation on exact cluster
beliefs.

1. [[Switching Constraint Factors]]: a relation chosen by a discrete outcome
2. [[Hierarchical Models]]: plates and tied parameters
3. [[Finding a Factor Graph]]: structure search and its scores
4. [[The Regulariser and the Loss]]: what may be learned on which objective

## The foundations, for readers from category theory

A factor is a parameterized statistical game once a polarity is chosen, and a Bayesian lens after
that. Notation: this vault's inputs $X$ are AutoBayes' $Y$ and vice versa
([[Channels and Polarity]] §"Notation").

1. [[Factors are Parameterized Statistical Games]]
2. [[Channels and Polarity]]
3. [[Inversions and Bayesian Lenses]]
4. [[Acausal Composition is a Hypergraph Category]]

The general theory is in the [CT-ML wiki](https://mathstruct.org/CategoryTheory-ML-Wiki/).

## Everything else

- **[[Map of Content]]**: every note.
- **[[Start Here]]**: how the vault is organised and its conventions.
- **[[Refactor 2026-11]]**: the state of the code, what is verified and what is not yet reviewed.
- **[[README]]**: the project pitch.
- **[API documentation](@API@)**: the Julia packages, and the tutorials.

The vault is written for [Obsidian](https://obsidian.md) and rendered here with
[icosahedrite](https://github.com/MathStruct/Icosahedrite), including its `tikz` diagrams, which are
compiled to SVG at build time. The graph view is the site's rather than Obsidian's.
MD

# Replace literally: URLs can contain sed replacement characters (&, # and backslashes).
# Read before writing, so no temporary file can become staged content.
python3 - "$CONTENT/index.md" "$API_URL" <<'PYTHON'
import sys
from pathlib import Path
page = Path(sys.argv[1])
text = page.read_text(encoding="utf-8")
page.write_text(text.replace("@API@", sys.argv[2]), encoding="utf-8")
PYTHON

# --- 3b. lint: display math that Obsidian accepts but remark-math truncates on -----------
# A `$$` block opened with content on the fence line and closed with `$$` at the end of a
# later content line is an *unclosed fence* to remark-math: everything after it vanishes from
# the rendered page, silently. Obsidian renders it fine, so nothing else catches this.
# Fences must sit on their own lines. Refuse to build rather than publish truncated pages.
python3 - "$CONTENT" <<'PY'
import sys, glob, os, re
root = sys.argv[1]
bad = []
for f in glob.glob(os.path.join(root, "**", "*.md"), recursive=True):
    fence = None
    opened = None
    with open(f, encoding="utf-8") as note:
        for i, line in enumerate(note, 1):
            r = re.sub(r"^\s*(?:>\s*)+", "", line).strip()
            marker = re.match(r"(`{3,}|~{3,})(.*)", r)
            if marker and marker[1][0] == "`" and "`" in marker[2]:
                marker = None   # inline code (```x```): a backtick fence's info string has no backtick
            if fence:
                if marker and marker[1].startswith(fence) and not marker[2].strip():
                    fence = None
                continue
            if marker:
                fence = marker[1]
                opened = None
                continue
            if opened is not None and r.endswith("$$"):
                if r != "$$":
                    bad.append((os.path.relpath(f, root), opened))
                opened = None
            elif r.startswith("$$") and len(r) > 2 and not r.endswith("$$"):
                opened = i
if bad:
    print("!! display-math blocks that would truncate their page (put the $$ fences on their own lines):")
    for f, n in bad: print(f"   {f}:{n}")
    sys.exit(1)
PY

# --- 3c. dates: each page as old as its source's last change, not as new as this copy ----
python3 "$HERE/git_dates.py" "$CONTENT"

# --- 4. build ---------------------------------------------------------------------
if [[ $SERVE -eq 1 ]]; then
  exec "$QUARTZ/mathstruct/site.sh" "$HERE" "$CONTENT" "$OUT" --serve
else
  "$QUARTZ/mathstruct/site.sh" "$HERE" "$CONTENT" "$OUT"
  python3 "$HERE/redirects_api.py" "$OUT"
  echo ">> vault built into ${OUT#$ROOT/} ($(find "$OUT" -name '*.html' | wc -l) pages)"
  # KaTeX renders with throwOnError:false, so a bad formula becomes red text rather than a
  # failed build. Surface them here (e.g. \tag in a single-line $$...$$, which remark-math
  # parses as *inline* math — put such fences on their own lines).
  if grep -rl 'katex-error' "$OUT" --include='*.html' >/dev/null; then
    echo "!! KaTeX parse errors in:"
    grep -rho 'katex-error" title="[^"]*"' "$OUT" --include='*.html' | sort | uniq -c || true
    grep -rl 'katex-error' "$OUT" --include='*.html' | sed "s#^$OUT/#   #"
    exit 1
  fi
fi
