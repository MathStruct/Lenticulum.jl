# Testing

**Nix shell.** `nix develop` (`flake.nix`, optional) gives elan, Node and Python; Julia is the system's
if `julia` is on the `PATH`, and nixpkgs' otherwise. In a cloud container run
`bash tools/cloud_setup.sh julia` (or `lean`) once instead: every later shell then has it.

**Tests.** Each package is its own environment, and the packages find each other through
`[sources]` paths:

```sh
export JULIA_NUM_THREADS=auto   # Pkg.test starts a new process; it takes threads from here, not from -t
julia -t auto --project=lib/Lenticulum.jl -e 'using Pkg; Pkg.test()'             # one package
julia -t auto --project=lib/VariationalDiffusion.jl -e 'using Pkg; Pkg.test()'
```

Run times (2026-11-10, one machine, thread count not recorded): LenticulumCore 1 min, Mycelium
1 min, MyceliumLearning 6 min, VariationalDiffusion 6 min. Lenticulum's suite has two tiers
(2026-11-21, 8 threads): the fast tier, the default, about 26–29 min; the slow tier, the tests that differentiate
through replays, plates and element types, about 22 min more (28 min alone, with its own compilation). `LENTICULUM_SLOW_TESTS=true` runs both,
`=only` the slow tier alone (`lib/Lenticulum.jl/test/runtests.jl` says which files and testsets are
slow; a new test that compiles for minutes goes there). CI runs the fast tier on every push and the slow
tier beside it in `Slow.yml`: weekly, on pull requests that change what it tests, and on pushes that touch the AD code (the
workflow's `paths`). Locally, run the slow tier too before a commit that touches those paths. The suites are
independent; run up to three at once, each with its output sent to a file, and read the tail of
a file only when its suite failed. While working, run the narrowest gate that covers the change:
to iterate on one testset, run the file's header (everything before the outer `@testset`) plus
that testset as a script. Run the suites of every package the change touches, and of the
packages that depend on it, once before a commit that no pull request will test; for a pull request GitHub
runs them (`AGENTS.md`, rule 3 of the cloud sessions). Tests compare
against closed forms (Gaussian mixtures, linear-Gaussian models, enumeration) wherever one
exists; keep it that way.

**Static checks.** Every suite ends with `test/aqua.jl` (Aqua.jl: ambiguities, unbound type
parameters, undefined exports, stale dependencies, compat bounds, piracy, persistent tasks). An
exception goes into that file with its reason; a new dependency needs a `[compat]` entry.


## Type audit

For each affected CI matrix package, follow .github/workflows/CI.yml after instantiation. Set package to the package directory relative to the repository root.

```bash
env=$package
[[ -f "$env/test/Project.toml" ]] && env="$env/test"
julia --project="$env" tools/type_audit.jl --check "$(basename "$package" .jl)"
```

Justify any exceptions. For audit tooling changes instantiate tools and run `julia --project=tools tools/test/type_audit.jl`. Check the separate device job and AGENT-ENGINEERING.md for device-facing work.
