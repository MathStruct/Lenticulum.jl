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
# The factors that an AD matrix checks in a loop, with "$name" in the row name.
LOOPED = ["ClusterFactor", "OverlayFactor"]


def types(pattern):
    found = set()
    for path in ROOT.glob("lib/*/src/*.jl"):
        found.update(re.findall(pattern, path.read_text(), re.M))
    return found


def ad_rows(path):
    """{factor: {operation: {backend: state}}} of one AD matrix file.

    A state is "passes", "fails", "not run" or "mutates".
    """
    text = path.read_text()
    operations = "(energy|factor_message|local_free_energy)"
    rows = {}

    def row(operation, factor):
        return rows.setdefault(factor, {}).setdefault(operation, dict.fromkeys(BACKENDS, "passes"))

    def skip(operation, factor):
        row(operation, factor).update(dict.fromkeys(BACKENDS, "not run"))

    def entries(name):
        block = re.search(rf"const {name} = Dict\{{String,Tuple\}}\((.*?)\n\)", text, re.S)
        for operation, factor, backends in re.findall(rf'"{operations}/(\w+)" => \(([^)]*)\)', block.group(1) if block else ""):
            yield operation, factor, re.findall(r'"([\w.]+)"', backends)

    for operation, factor in re.findall(rf'(?:check_gradient|gradient_row)\("{operations}/(\w+)"', text):
        row(operation, factor)
    for operation, factor in re.findall(rf'skip_row\("{operations}/(\w+)"', text):
        skip(operation, factor)
    # Interpolated row names. A form that is not read here must not vanish from the table.
    for operation, variable in re.findall(rf'"{operations}/\$(\(nameof\(T\)\)|\w+)', text):
        if variable == "name":
            for factor in LOOPED:
                row(operation, factor)
        elif variable == "(nameof(T))":
            for factor in re.findall(r"\w+", re.search(r"for T in \(([^)]*)\)", text).group(1)):
                skip(operation, factor)
        else:
            raise ValueError(f"{path}: a row name with ${variable} is not read")
    for operation, factor, backends in entries("BROKEN"):
        for backend in backends:
            row(operation, factor)[backend] = "fails"
    for operation, factor, backends in entries("MUTATES"):
        for backend in backends:
            row(operation, factor)[backend] = "mutates"
    for operation, factor, backends in re.findall(rf'skipped = row == "{operations}/(\w+)" \? \(([^)]*)\)', text):
        for backend in re.findall(r'"([\w.]+)"', backends):
            row(operation, factor)[backend] = "not run"
    return rows


def cell(operations, backend):
    """What the matrix records for one factor and backend, operation by operation: nothing hides anything else."""
    words = {"energy": "energy", "factor_message": "message", "local_free_energy": "free energy"}
    labels = (("fails", "fails"), ("not run", "not run"), ("passes", "passes"),
              ("mutates", "passes but changes captured data"))
    parts = []
    for state, label in labels:
        names = [word for operation, word in words.items() if operations.get(operation, {}).get(backend) == state]
        if names:
            parts.append(f"{label}: {', '.join(names)}")
    return "; ".join(parts)


def derivative_table():
    out = ["| factor | " + " | ".join(BACKENDS) + " | file |", "|---" * (len(BACKENDS) + 2) + "|"]
    for package in ("Lenticulum", "Mycelium"):
        file = f"lib/{package}.jl/test/ad_matrix.jl"
        for factor, operations in sorted(ad_rows(ROOT / file).items()):
            if factor.startswith("P36"):        # a fixture of the test, not a factor of the package
                continue
            out.append(f"| `{factor}` | " + " | ".join(cell(operations, b) for b in BACKENDS) + f" | `{file}` |")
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
    for name in sorted(n for n in factors | schedules if not n.startswith("_")):        # `_Name` is internal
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
