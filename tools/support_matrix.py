#!/usr/bin/env python3
"""Keeps vault/Project/Supported Release.md (Q64) from going stale.

    python3 tools/support_matrix.py            # check; exit status 1 if the note no longer fits the repository
    python3 tools/support_matrix.py --write    # rewrite the generated derivative table, then check

It checks what can be read off the files: every factor and schedule type of lib/*/src is in the note, every cited
test file exists and its package's runtests.jl includes it, a "supported" cell cites one, the platforms and
Julia versions are those of .github/workflows, and the derivative table matches the `BROKEN` lists of the AD matrices.
It does not check that a test shows what the note says it shows.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTE = ROOT / "vault/Project/Supported Release.md"
BEGIN, END = "<!-- generated: derivatives -->", "<!-- end generated -->"
BACKENDS = ["ForwardDiff", "Zygote", "Enzyme", "Mooncake"]

# What the workflows say. A change there fails the check until the note's platform tables are read again.
RUNNERS = {"ubuntu-latest"}
JULIA_VERSIONS = {"'1'", "'1.12'"}
OLDEST = ["ImplicitSolvers", "LenticulumCore", "Mycelium", "MyceliumLearning", "Lenticulum", "VariationalDiffusion"]
DEVICE_JOB = ["ImplicitSolvers", "Mycelium", "MyceliumLearning"]


def types(pattern):
    found = set()
    for path in ROOT.glob("lib/*/src/*.jl"):
        found.update(re.findall(pattern, path.read_text(), re.M))
    return found


def ad_rows(path):
    """{factor: {backend: failing operations}} of one AD matrix file."""
    text = path.read_text()
    rows = {}
    for name in re.findall(r'(?:check_gradient|gradient_row)\("((?:energy|factor_message|local_free_energy)/\w+)"', text):
        rows.setdefault(name.split("/")[1], {})
    block = re.search(r"const BROKEN = Dict\{String,Tuple\}\((.*?)\n\)", text, re.S)
    broken = block.group(1) if block else ""
    for operation, factor, backends in re.findall(r'"(energy|factor_message|local_free_energy)/(\w+)" => \(([^)]*)\)', broken):
        for backend in re.findall(r'"([\w.]+)"', backends):
            rows.setdefault(factor, {}).setdefault(backend, []).append(operation)
    return rows


def derivative_table():
    words = {"energy": "energy", "factor_message": "message", "local_free_energy": "free energy"}
    out = ["| factor | " + " | ".join(BACKENDS) + " | file |", "|---" * (len(BACKENDS) + 2) + "|"]
    for package in ("Lenticulum", "Mycelium"):
        file = f"lib/{package}.jl/test/ad_matrix.jl"
        for factor, broken in sorted(ad_rows(ROOT / file).items()):
            if factor.startswith("P36"):        # a fixture of the test, not a factor of the package
                continue
            cells = ["fails: " + ", ".join(words[o] for o in broken[b]) if b in broken else "passes" for b in BACKENDS]
            if factor == "ScaleShiftFactor":
                cells[2] = "message not run"
            if factor == "ExposedFactor":
                cells[2] = "passes, but changes captured data"
            out.append(f"| `{factor}` | " + " | ".join(cells) + f" | `{file}` |")
    return "\n".join(out)


def included(test_file):
    """Whether the runtests.jl of the package names the file."""
    runtests = test_file.parent / "runtests.jl"
    return test_file.name == "runtests.jl" or f'"{test_file.name}"' in runtests.read_text()


def check(text):
    problems = []
    factors = types(r"^(?:mutable )?struct (\w+)[^\n]*<:\s*(?:LenticulumCore\.)?AbstractLenticulum\w*Factor") | \
        types(r"^(?:mutable )?struct (\w+)[^\n]*<:\s*\n\s*(?:LenticulumCore\.)?AbstractLenticulum\w*Factor")
    schedules = types(r"^(?:mutable )?struct (\w+)[^\n]*<: AbstractSchedule")
    for name in sorted(factors | schedules):
        if f"`{name}`" not in text:
            problems.append(f"{name} is not in the note")
    keys = dict(re.findall(r"^- \[(\w+)\] `([^`]+)`", text, re.M))
    for key, file in keys.items():
        path = ROOT / file
        if not path.is_file():
            problems.append(f"[{key}]: {file} does not exist")
        elif "/test/" in file and not included(path):
            problems.append(f"[{key}]: {file} is not included by runtests.jl")
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("|"):
            for column, cell in enumerate(line.split("|")[1:-1]):
                cited = re.findall(r"\[(\w+)\](?!\])", cell)
                problems += [f"line {number}: unknown key [{k}]" for k in cited if k not in keys]
                if column and cell.strip().startswith("supported") and not cited:
                    problems.append(f"line {number}: a supported cell without a test file")

    workflows = "".join(p.read_text() for p in sorted((ROOT / ".github/workflows").glob("*.yml")))
    runners = set(re.findall(r"runs-on: *(.+?) *$", workflows, re.M))
    if runners != RUNNERS:
        problems.append(f"workflow runners are now {sorted(runners)}: read the platform table again")
    versions = set(re.findall(r"^ +version: *('[\d.]+')", workflows, re.M))
    if versions != JULIA_VERSIONS:
        problems.append(f"Julia versions of the workflows are now {sorted(versions)}: read the Julia table again")
    for file, job, expected in (("Weekly.yml", "oldest", OLDEST), ("CI.yml", "device", DEVICE_JOB)):
        body = (ROOT / ".github/workflows" / file).read_text()
        body = re.search(rf"^  {job}:\n(.*?)(?=^  [#\w]|\Z)", body, re.M | re.S).group(1)
        listed = re.findall(r"- lib/(\w+)\.jl", body)
        if listed != expected:
            problems.append(f"{file}, job {job}: the packages are now {listed}")
    for package in sorted(p.name[:-3] for p in (ROOT / "lib").iterdir() if p.name.endswith(".jl")):
        if not re.search(rf"^\| `{package}` \|", text, re.M):
            problems.append(f"package {package} has no row")

    generated = text[text.index(BEGIN) + len(BEGIN):text.index(END)].strip()
    if generated != derivative_table():
        problems.append("the derivative table is stale: run with --write")
    return problems


def main():
    text = NOTE.read_text()
    if "--write" in sys.argv:
        head, rest = text.split(BEGIN)
        text = f"{head}{BEGIN}\n{derivative_table()}\n{END}{rest.split(END)[1]}"
        NOTE.write_text(text)
    problems = check(text)
    for problem in problems:
        print(problem)
    print("support matrix: " + (f"{len(problems)} problems" if problems else "consistent with the repository"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
