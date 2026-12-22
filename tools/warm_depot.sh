#!/usr/bin/env bash
# Install and precompile everything the test suites load, without running a test (Q50; CI.yml, job depot).
# Twice per package, because precompiled code is kept per set of flags: as `Pkg.test` runs the suite
# (--check-bounds=yes), and as tools/type_audit.jl loads the test environment (no flags).
# An environment that fails is reported and skipped: this only fills a cache, the suites decide.
set -uo pipefail
cd "$(dirname "$0")/.."
export JULIA_CPU_TARGET="${JULIA_CPU_TARGET-x86-64-v3}"
for pkg in lib/*.jl; do
  echo "::group::$pkg"
  julia --project="$pkg" -e 'using Pkg; Pkg.instantiate(update_registry = false, allow_autoprecomp = false)' &&
    julia --project="$pkg/test" --check-bounds=yes -e 'using Pkg; Pkg.precompile()' &&
    julia --project="$pkg/test" -e 'using Pkg; Pkg.precompile()' ||
    echo "::warning::$pkg was not precompiled"
  echo "::endgroup::"
done
du -sh "$(julia -e 'print(first(DEPOT_PATH))')"/* || true
