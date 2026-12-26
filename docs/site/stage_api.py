#!/usr/bin/env python3
"""Put the API documentation (docs/src) and the tutorials into the staged vault, at api/dev/.

The pages are written in Documenter's syntax (`@autodocs`, `@ref`, `@id`, `@cite`), which the engine
reads. Until December 2026 Documenter.jl built them, at api/dev/<page>/ instead of api/dev/<page>:
redirects_api.py keeps these addresses.

The tutorials come from docs/src/tutorials, where docs/make.jl has run them. Without it (no Julia
needed) their text and code are taken from docs/literate, without what the code prints and draws.

Usage: stage_api.py <content dir>   (docs/site/build.sh runs it)
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "src"
LITERATE = ROOT / "docs" / "literate"


def literate(script):
    """A Literate.jl script as Markdown, without running it: `# ` lines are text, the rest is code."""
    out, code = [], []

    def flush():
        text = "\n".join(code).strip("\n")
        if text:
            out.extend(["", "````julia", text, "````", ""])
        code.clear()

    for line in script.splitlines():
        if line.startswith("#nb "):
            continue
        line = line.removeprefix("#md ")
        if line == "#" or line.startswith("# "):
            flush()
            out.append(line[2:])
        elif not re.search(r"#\s*hide\s*$", line):
            code.append(line)
    flush()
    return "\n".join(out) + "\n"


def stage(content):
    api = content / "api" / "dev"
    shutil.copytree(SRC, api)
    if not (SRC / "tutorials").is_dir():
        print(">> tutorials: docs/make.jl has not run them, so they are shown without results")
        (api / "tutorials").mkdir()
        for script in sorted(LITERATE.glob("*.jl")):
            page = api / "tutorials" / f"{script.stem}.md"
            page.write_text(literate(script.read_text(encoding="utf-8")), encoding="utf-8")
    print(f">> staged {len(list(api.rglob('*.md')))} pages of the API documentation")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
