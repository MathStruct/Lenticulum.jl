import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bib2vault
import bib2cff
import check_notes
import zenodo


class BibliographyTests(unittest.TestCase):
    def test_unclosed_field(self):
        with self.assertRaisesRegex(ValueError, "sample: unclosed"):
            list(bib2vault.entries("@article{sample, title={unclosed"))

    def test_unclosed_field_before_another_entry(self):
        # review Q45 #2: the scan must not borrow a later entry's braces
        with self.assertRaisesRegex(ValueError, "a"):
            list(bib2vault.entries("@article{a, title={unclosed, year={2020}}\n\n@article{b, title={B}, year={2021}}"))

    def test_dashes(self):
        self.assertEqual(bib2vault.clean("a---b--c"), "a—b–c")

    def test_names(self):
        self.assertEqual(
            bib2cff.persons("First de la Last and Last, Jr, First and {World Health Organization}"),
            [{"family-names": "de la Last", "given-names": "First"},
             {"family-names": "Last", "given-names": "First", "name-suffix": "Jr"},
             {"name": "World Health Organization"}])

    def test_brace_groups_are_one_token(self):
        # review Q45 #3: BibTeX treats a brace group as one word
        self.assertEqual(
            bib2cff.persons('Jan {Van der Merwe} and {Institut f{\\"u}r Mathematik} and {De Gruyter} Editors'),
            [{"family-names": "Van der Merwe", "given-names": "Jan"},
             {"name": "Institut für Mathematik"},
             {"family-names": "Editors", "given-names": "De Gruyter"}])

    def test_family_only(self):
        self.assertEqual(zenodo.person({"family-names": "Solo"}), {"name": "Solo"})

    def test_abstract(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cff = root / "citation"
            cff.write_text("title: Example\nrepository-code: example\nabstract: >-\n  <x> & y\n")
            bib = root / "bib"
            bib.write_text("")
            out = root / "out"
            with patch.multiple(zenodo, CFF=cff, CONTRIB=root / "missing", BIB=bib, OUT=out):
                zenodo.main()
            self.assertEqual(json.loads(out.read_text())["description"], "<p>&lt;x&gt; &amp; y</p>")


class NoteTests(unittest.TestCase):
    def check_sample(self, contents):
        from contextlib import chdir, redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("lib/ImplicitSolvers.jl/src").mkdir(parents=True)
            Path("lib/ImplicitSolvers.jl/src/solve.jl").touch()
            Path("Topic.md").write_text(contents)
            Path("AGENTS.md").write_text(r"[[Name\|alias]] and [[wikilinks]]")
            output = StringIO()
            with patch("subprocess.check_output", return_value=b"Topic.md\nAGENTS.md\n"), redirect_stdout(output):
                check_notes.main()
            return output.getvalue()

    def test_wikilinks(self):
        self.assertIn("basename): 0", self.check_sample(r"[[Topic\|alias]] [[Topic\]]"))

    def test_package_roots(self):
        self.assertIn("lib/*/): 0", self.check_sample("`src/solve.jl`"))

    def test_tool_paths(self):
        output = self.check_sample("`tools/missing.jl` `gpu/missing.jl` `benchmark/missing.jl`")
        self.assertIn("lib/*/): 3", output)


class BuildTests(unittest.TestCase):
    script = (Path(__file__).resolve().parents[1] / "build.sh").read_text()

    def run_section(self, start, end, files):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, value in files.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(value)
            section = self.script.split(start, 1)[1].split(end, 1)[0]
            result = subprocess.run(
                ["bash", "-c", '''set -euo pipefail
ROOT=$PWD
CONTENT=$PWD/content
OUT=$PWD
HERE=$PWD/docs/site
ICOSAHEDRITE_DIR=$PWD/quartz
git() { printf 'sample-revision\\n'; }
''' + section],
                cwd=root, text=True, capture_output=True)
            return result, {str(p.relative_to(root)): p.read_text()
                            for p in root.rglob("*") if p.is_file() and p.suffix != ".pyc"}

    def test_engine_revision_with_override(self):
        result, _ = self.run_section(
            'ICOSAHEDRITE_REF="${ICOSAHEDRITE_REF:-main}"\n',
            "# docs/site/ holds",
            {})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("engine commit: sample-revision", result.stdout)

    def test_engine_dir_without_git(self):
        # review Q45 #5: an ICOSAHEDRITE_DIR that is not a git checkout still builds
        section = self.script.split('ICOSAHEDRITE_REF="${ICOSAHEDRITE_REF:-main}"\n', 1)[1].split("# docs/site/ holds", 1)[0]
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run(["bash", "-c", "set -euo pipefail\nICOSAHEDRITE_DIR=" + tmp + "\n" + section],
                               cwd=tmp, text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("engine commit: unknown", r.stdout)

    def test_stage_bibliography(self):
        result, files = self.run_section(
            'mkdir -p "$CONTENT"\n',
            "# the implementation notes",
            {"vault/Bibliography.md": "tracked bibliography",
             "docs/src/refs.bib": "@article{sample, title={Example}}",
             **{f"docs/site/{name}": (Path(__file__).resolve().parents[1] / name).read_text()
                for name in ("bib2vault.py", "bib2cff.py", "zenodo.py", "stage_api.py")},
             "CITATION.cff": "title: Example\nrepository-code: example\n"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(files["vault/Bibliography.md"], "tracked bibliography")
        self.assertIn("Example", files["content/Bibliography.md"])

    def test_extensions_staged(self):
        result, files = self.run_section(
            "# the implementation notes that sit beside the Julia source\n",
            "# the root-level note",
            {"lib/P.jl/ext/Example.md": "[[lib/P.jl/ext/Example]]"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(files.get("content/lib/P.jl/Example.md"), "[[lib/P.jl/Example]]")

    def test_readme_links(self):
        result, files = self.run_section(
            "# and links to other files in the repository go to GitHub.\n",
            "# the site's front page",
            {"README.md": "[local](vault/A%20B.md) [remote](https://example.test/a%20b)\n",
             "README.zh-CN.md": "[en](README.md) [local](vault/A%20B.md)\n",
             "content/README.md": ""})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(files["content/README.md"], "[local](A-B) [remote](https://example.test/a%20b)\n")
        self.assertEqual(files["content/README.zh.md"],
                         "[en](https://github.com/MathStruct/Lenticulum.jl/blob/master/README.md) [local](A-B)\n")

    def test_math_lint(self):
        for text, code in [
            ("```md\n$$a\nb$$\n```\n~~~md\n$$a\nb$$\n~~~\n", 0),
            ("> $$a\n> b$$\n", 1),
            ("> $$a\n> $$\n", 0),
            # review Q45 #6: inline triple-backtick code is not a fence
            ("```x``` is inline code\n\n$$a\nb$$\n", 1),
        ]:
            with self.subTest(text=text):
                result, _ = self.run_section(
                    "# Fences must sit on their own lines. Refuse to build rather than publish truncated pages.\n",
                    "# --- 3c.", {"content/math.md": text})
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)

    def test_katex_without_title(self):
        result, _ = self.run_section(
            "  # parses as *inline* math — put such fences on their own lines).\n",
            "\nfi", {"bad.html": '<span class="katex-error">bad</span>'})
        self.assertEqual(result.returncode, 1)
        self.assertIn("bad.html", result.stdout)

    def test_dates_of_names_beyond_ascii(self):
        import os, shutil, subprocess
        script = Path(__file__).resolve().parents[1] / "git_dates.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("docs/site", "vault", "content"):
                (root / folder).mkdir(parents=True)
            shutil.copy(script, root / "docs/site")
            names = ["Plain Name.md", "Plücker.md", "因子图.md"]
            for name in names:
                (root / "vault" / name).write_text("x")
                (root / "content" / name).write_text("x")
            git = ["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]
            env = {**os.environ, "GIT_COMMITTER_DATE": "2020-01-02T00:00:00Z"}
            for args in (["init", "-q"], ["add", "vault"], ["commit", "-q", "-m", "x"]):
                subprocess.run([*git, *args], check=True, env=env)
            subprocess.run([sys.executable, str(root / "docs/site/git_dates.py"), str(root / "content")],
                           check=True, capture_output=True)
            self.assertEqual({(root / "content" / name).stat().st_mtime for name in names}, {1577923200.0})


class DeployTests(unittest.TestCase):
    def run_fragment(self, start, end, preamble):
        import subprocess
        script = (Path(__file__).resolve().parents[1] / "deploy_vault.sh").read_text()
        fragment = start + script.split(start, 1)[1]
        if end:
            fragment = fragment.split(end, 1)[0]
        return subprocess.run(["bash", "-c", "set -euo pipefail\n" + preamble + fragment],
                              text=True, capture_output=True)

    def test_credentials_stay_out_of_clone_url(self):
        result = self.run_fragment('REMOTE="${PAGES_REMOTE', 'cd "$WORK"', """
GITHUB_TOKEN=sample-token
GITHUB_REPOSITORY=example/site
WORK=/unused
git() { printf '%s\\n' "$*"; }
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("https://github.com/example/site.git", result.stdout)
        self.assertNotIn("sample-token", result.stdout)

    def test_retry_reapplies_the_vault(self):
        result = self.run_fragment("for attempt in 1 2 3; do", None, """
TARGET=preview
pushes=0
apply_vault() { echo apply; }
git_remote() { git "$@"; }
git() {
    echo "$1"
    case "$1" in
      push) pushes=$((pushes + 1)); [[ $pushes == 2 ]];;
      pull) return 1;;
    esac
}
""")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines()[:6],
                         ["apply", "push", "fetch", "checkout", "apply", "push"])


class ApiTests(unittest.TestCase):
    site = Path(__file__).resolve().parents[1]

    def test_a_tutorial_that_was_not_run(self):
        import runpy
        literate = runpy.run_path(str(self.site / "stage_api.py"))["literate"]
        script = "# # [One](@id one)\n#nb # for the notebook\n#md # [Get it](one.ipynb)\n#\nx = 1\ny = 2 #hide\n\nx\n\n# ## Next\n"
        self.assertEqual(literate(script),
                         "# [One](@id one)\n[Get it](one.ipynb)\n\n\n````julia\nx = 1\n\nx\n````\n\n## Next\n")

    def test_old_addresses(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            site, dev = Path(tmp, "site"), Path(tmp, "dev")
            for page in ("index", "api/dev/index", "api/dev/p/index", "api/dev/p/core", "api/dev/p/v1.2"):
                target = site / f"{page}.html"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("page")
            subprocess.run([sys.executable, self.site / "redirects_api.py", site], check=True, capture_output=True)
            self.assertIn('url=../core"', (site / "api/dev/p/core/index.html").read_text())
            self.assertEqual((site / "api/dev/p/index.html").read_text(), "page")      # a real page stays
            subprocess.run([sys.executable, self.site / "redirects.py", site, dev], check=True, capture_output=True)
            for old, new in {"": "", "p/": "p", "p/core/": "p/core"}.items():
                self.assertIn(f'url=https://mathstruct.org/Lenticulum.jl/api/dev/{new}"',
                              (dev / old / "index.html").read_text())
            self.assertFalse((dev / "vault/api").exists())
