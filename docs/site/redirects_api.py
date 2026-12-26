#!/usr/bin/env python3
"""Redirects at the addresses that the API documentation had when Documenter.jl built it.

Documenter's pages were at api/dev/<page>/, the engine's are at api/dev/<page>. For each page this
writes <page>/index.html beside <page>.html (GitHub Pages serves both), which leads to it and takes
the #section along.

Usage: redirects_api.py <built site>   (docs/site/build.sh runs it)
"""
import sys
from pathlib import Path

api = Path(sys.argv[1]) / "api" / "dev"
n = 0
for page in sorted(api.rglob("*.html")):
    old = page.with_suffix("") / "index.html"
    if page.name == "index.html" or old.exists():
        continue
    old.parent.mkdir(exist_ok=True)
    old.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Moved</title>
<meta name="robots" content="noindex">
<script>location.replace("../{page.stem}" + location.hash)</script>
<meta http-equiv="refresh" content="0; url=../{page.stem}">
</head><body><p>This page has moved to <a href="../{page.stem}">{page.stem}</a>.</p></body></html>
""", encoding="utf-8")
    n += 1
print(f">> wrote {n} redirects at Documenter's addresses")
