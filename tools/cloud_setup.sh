#!/usr/bin/env bash
# Julia or Lean in a cloud container, where Nix is installed and neither of them is.
#   bash tools/cloud_setup.sh julia     Julia from flake.nix, about 5 s
#   bash tools/cloud_setup.sh lean      elan, the toolchain of lean/lean-toolchain and Mathlib's prebuilt files, about 8 GB
# Both put their commands into /usr/local/bin, so that every later shell finds them. Running it again is harmless.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bin=/usr/local/bin

link() { # every command of the Nix package $1 into $bin
  local out
  out=$(nix build --no-link --print-out-paths --inputs-from "$root" "$1")
  ln -sf "$out"/bin/* "$bin/"
}

case "${1:-}" in
  julia)
    # The package server redirects to storage.julialang.net, which the network of the container may refuse. Without a
    # server Pkg takes the registry and the packages from GitHub. A JULIA_PKG_SERVER that is set wins.
    if ! command -v julia >/dev/null; then
      out=$(nix build --no-link --print-out-paths --inputs-from "$root" "$root#julia")
      printf '#!/bin/sh\nexport JULIA_PKG_SERVER="${JULIA_PKG_SERVER-}"\nexec %s/bin/julia "$@"\n' "$out" > "$bin/julia"
      chmod +x "$bin/julia"
    fi
    julia --version
    ;;
  lean)
    command -v elan >/dev/null || link nixpkgs#elan
    # elan asks release.lean-lang.org which toolchains exist, and the network of the container may refuse that host.
    # The toolchain is therefore unpacked where elan looks for it.
    name=$(tr -d '[:space:]' < "$root/lean/lean-toolchain") # leanprover/lean4:v4.37.1
    version=${name##*:}
    dir=${ELAN_HOME:-$HOME/.elan}/toolchains/$(sed 's#/#--#; s#:#---#' <<< "$name")
    if [ ! -x "$dir/bin/lean" ]; then
      case "$(uname -m)" in x86_64) arch=linux ;; aarch64) arch=linux_aarch64 ;; *) echo "no toolchain for $(uname -m)" >&2; exit 1 ;; esac
      zstd=$(nix build --no-link --print-out-paths --inputs-from "$root" 'nixpkgs#zstd^bin')/bin/zstd
      rm -rf "$dir.part" && mkdir -p "$dir.part"
      curl -fsSL "https://releases.lean-lang.org/lean4/$version/lean-${version#v}-$arch.tar.zst" |
        "$zstd" -dc | tar -x --strip-components=1 -C "$dir.part"
      mv "$dir.part" "$dir"
    fi
    cd "$root/lean"
    lean --version
    lake exe cache get
    ;;
  *)
    sed -n '2,5p' "${BASH_SOURCE[0]}" >&2
    exit 2
    ;;
esac
