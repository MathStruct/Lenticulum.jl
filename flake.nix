{
  description = "Development shell of Lenticulum.jl: Julia, Lean, and what the vault's build needs";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs = { self, nixpkgs }:
    let
      # the platforms nixpkgs has Julia's own binaries for
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      # the Julia the shell falls back to; julialang.org's build, not one compiled by nixpkgs
      packages = forAllSystems (pkgs: { julia = pkgs.julia-bin; });

      devShells = forAllSystems (pkgs:
        let
          # The derivation, not its output: the shell then does not depend on Julia itself, and Nix
          # fetches it only when the hook below asks for it.
          juliaDrv = builtins.unsafeDiscardOutputDependency pkgs.julia-bin.drvPath;
        in
        {
          default = pkgs.mkShellNoCC {
            packages = [
              pkgs.elan # reads lean/lean-toolchain, so Lean's version is set there and not here
              pkgs.git
              pkgs.nodejs_22 # docs/site/build.sh
              pkgs.python3 # docs/site/*.py
            ];
            # The system's Julia first (juliaup's too); Nix's only when there is none.
            shellHook = ''
              if ! command -v julia >/dev/null 2>&1; then
                echo "No Julia on this system, using the one from nixpkgs (${pkgs.julia-bin.version})." >&2
                if julia_out="$(nix-store --realise ${juliaDrv})"; then
                  export PATH="$PATH:$julia_out/bin"
                else
                  echo "Nix could not fetch Julia; install it from https://julialang.org." >&2
                fi
                unset julia_out
              fi
            '';
          };
        });
    };
}
