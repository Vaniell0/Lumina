{
  description = "Lumina — Photo-to-Manga Neural Stylization";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems
        (system: f (import nixpkgs { inherit system; }));

      mkProject = pkgs:
        let
          stdenv = pkgs.gcc15Stdenv;
          lib    = pkgs.lib;

          src = lib.cleanSourceWith {
            src = ./.;
            filter = path: type:
              let b = builtins.baseNameOf path; in
              !(b == "build" || b == "result" || b == ".git" || b == ".direnv");
          };

          nativeDeps = with pkgs; [ cmake ninja pkg-config shaderc ];
          cppDeps    = with pkgs; [
            opencv fmt spdlog nlohmann_json
            vulkan-headers vulkan-loader kompute
          ];

          pythonTraining = pkgs.python3.withPackages (ps: with ps; [
            torch numpy opencv4 pillow tqdm
          ]);

          lumina = stdenv.mkDerivation {
            pname   = "lumina";
            version = "0.2.0";
            inherit src;

            nativeBuildInputs = nativeDeps;
            buildInputs       = cppDeps;

            cmakeFlags = [ "-DCMAKE_BUILD_TYPE=Release" ];

            meta = {
              description = "Photo-to-manga neural stylization (~100K params)";
              license     = lib.licenses.mit;
              platforms   = lib.platforms.unix;
            };
          };
        in { inherit lumina pythonTraining stdenv; };

    in {
      packages = forAllSystems (pkgs: {
        default = (mkProject pkgs).lumina;
      });

      devShells = forAllSystems (pkgs:
        let p = mkProject pkgs; in {
          default = (pkgs.mkShell.override { inherit (p) stdenv; }) {
            inputsFrom = [ p.lumina ];
            packages = [ p.pythonTraining pkgs.clang-tools pkgs.vulkan-tools ];
            shellHook = ''
              echo "Lumina dev shell: $(g++ --version | head -1)"
              echo "  C++23 inference + Python training (torch) + Vulkan/Kompute"
              export VK_ICD_FILENAMES=/run/opengl-driver/share/vulkan/icd.d/intel_icd.x86_64.json
            '';
          };
        });

      formatter = forAllSystems (pkgs: pkgs.nixpkgs-fmt);
    };
}
