{
  description = "Lumina — Photo-to-Manga Neural Stylization";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
      in {
        devShells.default = pkgs.mkShell {
          name = "lumina-dev";
          nativeBuildInputs = with pkgs; [ gcc15 cmake ninja pkg-config ];
          buildInputs = with pkgs; [
            opencv fmt spdlog nlohmann_json
            # C++ tooling
            clang-tools
            # Python training deps
            (python3.withPackages (ps: with ps; [
              torch numpy opencv4 pillow tqdm
            ]))
          ];
          shellHook = ''
            echo "Lumina dev shell ready (C++23 + Python training)"
          '';
        };

        packages.default = pkgs.stdenv.mkDerivation {
          pname = "lumina";
          version = "0.2.0";
          src = ./.;
          nativeBuildInputs = with pkgs; [ cmake ninja ];
          buildInputs = with pkgs; [ opencv fmt spdlog ];
          cmakeFlags = [ "-DCMAKE_BUILD_TYPE=Release" ];

          meta = with pkgs.lib; {
            description = "Photo-to-manga neural stylization (~100K params)";
            license = licenses.mit;
          };
        };
      }
    );
}
