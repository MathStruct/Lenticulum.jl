#!/usr/bin/env bash
# The CUDA tests of the newest `master`, on a computer of your own (Backlog Q67).
#
#     bash gpu/check.sh                     # test, keep the log (35 min on an RTX 3080, 2026-12-30)
#     bash gpu/check.sh --report            # also show the result on the commit at GitHub (needs `gh`, signed in)
#     bash gpu/check.sh --benchmarks        # also the device benchmarks (about 10 min)
#     bash gpu/check.sh --install-timer     # every Monday 10:00, or when the computer is next on (systemd)
#     bash gpu/check.sh --remove-timer
#
# It fetches and runs `master` only, in a clone of its own, so your checkout is not touched and nothing from a
# pull request is run. This is why it is not a self-hosted GitHub runner: in a public repository a pull request
# can bring a workflow that asks for such a runner, and would then run a stranger's code on your computer.
set -uo pipefail

REPO=MathStruct/Lenticulum.jl
URL="${LENTICULUM_GPU_CHECK_URL:-https://github.com/$REPO.git}"
HOME_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/lenticulum/gpu-check"
CLONE="$HOME_DIR/Lenticulum.jl"
UNITS="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

report=false benchmarks=false
for arg in "$@"; do
  case "$arg" in
    --report) report=true ;;
    --benchmarks) benchmarks=true ;;
    --install-timer)
      # the timer runs a copy, so that switching branches in the checkout does not change what it runs
      mkdir -p "$HOME_DIR" "$UNITS"
      cp "${BASH_SOURCE[0]}" "$HOME_DIR/check.sh"
      printf '%s\n' '[Unit]' 'Description=CUDA tests of Lenticulum.jl' '[Service]' 'Type=oneshot' 'Nice=10' \
        "Environment=\"PATH=$PATH\"" "ExecStart=/usr/bin/env bash \"$HOME_DIR/check.sh\" --report" \
        > "$UNITS/lenticulum-gpu.service"
      printf '%s\n' '[Unit]' 'Description=CUDA tests of Lenticulum.jl, weekly' '[Timer]' 'OnCalendar=Mon 10:00' \
        'Persistent=true' '[Install]' 'WantedBy=timers.target' > "$UNITS/lenticulum-gpu.timer"
      systemctl --user daemon-reload && systemctl --user enable --now lenticulum-gpu.timer || exit 1
      systemctl --user list-timers lenticulum-gpu.timer --no-pager
      exit 0 ;;
    --remove-timer)
      systemctl --user disable --now lenticulum-gpu.timer
      rm -f "$UNITS/lenticulum-gpu.timer" "$UNITS/lenticulum-gpu.service"
      systemctl --user daemon-reload
      exit 0 ;;
    *) echo "unknown option $arg; see the head of gpu/check.sh" >&2; exit 2 ;;
  esac
done

mkdir -p "$HOME_DIR/logs"
exec 9> "$HOME_DIR/lock"
flock -n 9 || { echo "a check is already running" >&2; exit 3; }

if [[ ! -d "$CLONE/.git" ]]; then
  git clone --quiet --branch master --single-branch "$URL" "$CLONE" || exit 1
fi
cd "$CLONE" || exit 1
git fetch --quiet origin master && git checkout --quiet --force --detach origin/master || exit 1
git clean -fdxq                 # the Manifests of the last run, so that the newest versions are tested, as in CI
sha=$(git rev-parse HEAD)
log="$HOME_DIR/logs/$(date +%Y-%m-%d-%H%M)-${sha:0:10}.log"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-auto}"

# The first step that fails is the result; each step is stopped after three hours.
failed=""
step() {
  local name="$1"; shift
  [[ -n "$failed" ]] && return
  echo "== $name"
  timeout 3h "$@" || failed="$name"
}
{
  echo "Lenticulum.jl $sha, $(date -Is)"
  step "instantiate" julia --project=gpu -e 'using Pkg; Pkg.instantiate()'
  # VariationalDiffusion's device tests run in its own test environment (gpu/runtests.jl)
  step "instantiate VariationalDiffusion" julia --project=lib/VariationalDiffusion.jl -e 'using Pkg; Pkg.instantiate()'
  # one of ImplicitSolvers' tests starts Julia in the package's own environment (test/krylovjl.jl)
  step "instantiate ImplicitSolvers" julia --project=lib/ImplicitSolvers.jl -e 'using Pkg; Pkg.instantiate()'
  step "device tests" julia --project=gpu gpu/runtests.jl
  $benchmarks && step "benchmarks" julia --project=gpu gpu/benchmarks.jl
  if [[ -z "$failed" ]]; then echo "RESULT success"; else echo "RESULT failure: $failed"; fi
} > >(tee "$log") 2>&1
wait $! 2>/dev/null             # until the log is written

if $report; then
  if [[ -z "$failed" ]]; then state=success text="passed"; else state=failure text="failed: $failed"; fi
  gh api -X POST "repos/$REPO/statuses/$sha" -f state="$state" -f context="GPU (CUDA)" -f description="$text, $(date +%F)" \
    --silent || echo "the result could not be shown on GitHub; it is in $log" >&2
fi
echo "log: $log"
[[ -z "$failed" ]]
