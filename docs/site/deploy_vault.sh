#!/usr/bin/env bash
# Deploy the vault build (docs/vault-build/, from docs/site/build.sh) to the gh-pages branch:
#
#   docs/site/deploy_vault.sh root       # master: the vault is the site's front page
#   docs/site/deploy_vault.sh preview    # the development branch: <site>/preview/
#
# Run by the Docs workflow after docs/make.jl. The build has the API documentation too, under
# api/dev/. The root belongs to it except for preview/, the documentation of releases until December
# 2026 (api/<tag>/, by Documenter), and the old release folders and versions.js from before the move. A root
# deploy also rewrites dev/, the site's address until October 2026, as redirect stubs to the new
# addresses (docs/site/redirects.py), so links into the old site keep working. Notes that moved
# inside the vault get stubs at their old addresses too (docs/site/redirects_moved.py, moved.tsv).
#
# Needs GITHUB_TOKEN and GITHUB_REPOSITORY (set in GitHub Actions); DRYRUN=1 stops before pushing.
set -euo pipefail

TARGET="${1:?usage: deploy_vault.sh root|preview}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
VAULT="$ROOT/docs/vault-build"
[[ -f "$VAULT/index.html" ]] || { echo "no vault build in $VAULT" >&2; exit 1; }

WORK="$(mktemp -d)"
[[ "${KEEP_WORK:-0}" == "1" ]] || trap 'rm -rf "$WORK"' EXIT; echo ">> working copy: $WORK"
REMOTE="${PAGES_REMOTE:-https://github.com/${GITHUB_REPOSITORY:-MathStruct/Lenticulum.jl}.git}"
git_remote() {
  if [[ "$REMOTE" == https://github.com/* && -n "${GITHUB_TOKEN:-}" ]]; then
    local credential
    credential="$(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 | tr -d '\n')"
    GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.extraHeader \
      GIT_CONFIG_VALUE_0="AUTHORIZATION: basic $credential" git "$@"
  else
    git "$@"
  fi
}
git_remote clone --quiet --depth 1 --branch gh-pages "$REMOTE" "$WORK"
cd "$WORK"

apply_vault() {
  case "$TARGET" in
    preview)
      rm -rf preview api/preview       # api/preview/: the preview's API docs until December 2026
      cp -a "$VAULT" preview
      python3 "$HERE/redirects_moved.py" "$VAULT" preview --prefix preview/
      ;;
    root)
      # everything at the root is the vault's, except what others own
      shopt -s dotglob nullglob
      for e in *; do
        case "$e" in .git|api|preview|dev|stable|versions.js|CNAME|.nojekyll) continue ;; esac
        [[ "$e" =~ ^[0-9]+-proto$ || "$e" =~ ^v[0-9] ]] && continue
        rm -rf -- "$e"
      done
      rm -rf api/dev                   # the rest of api/ is the releases'
      cp -a "$VAULT/." ./
      rm -rf dev
      python3 "$HERE/redirects.py" "$VAULT" dev
      python3 "$HERE/redirects_moved.py" "$VAULT" . --dev     # notes that moved in the refactor of 2026-11
      ;;
    *)
      echo "unknown target $TARGET (root or preview)" >&2; exit 1 ;;
  esac

  git add -A
  if git diff --cached --quiet; then
    echo ">> vault: nothing to deploy"
    exit 0
  fi
  git -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    commit --quiet -m "Vault: deploy to ${TARGET} from ${GITHUB_SHA:-local}"
  if [[ "${DRYRUN:-0}" == "1" ]]; then
    echo ">> dry run: would push $(git diff --stat HEAD~1 | tail -1)"
    exit 0
  fi
}

for attempt in 1 2 3; do
  if [[ "$attempt" != 1 ]]; then
    git_remote fetch --quiet --depth 1 origin gh-pages || continue
    git checkout --quiet --detach FETCH_HEAD
  fi
  apply_vault
  git_remote push --quiet origin HEAD:gh-pages && { echo ">> vault deployed to ${TARGET}"; exit 0; }
done
echo "!! could not push the vault" >&2
exit 1
