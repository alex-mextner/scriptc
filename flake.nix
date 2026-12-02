{
  description = "scriptc — compile TypeScript and JavaScript to fast native executables and WebAssembly";

  inputs = {
    # Pinned to the same nixpkgs revision as its consumers (wraps NixOS/nixpkgs
    # 8edc0c72e3a38faf5434e40d1f19431125fe4b30). Provides exact LLVM 23.1.3, which
    # native/llvm-codegen/CMakeLists.txt (find_package(LLVM 23.1.3 EXACT)) and
    # packages/compiler/src/backend/native-codegen-core.ts (NATIVE_CODEGEN_LLVM_VERSION)
    # both require.
    nixpkgs.url = "github:cachix/devenv-nixpkgs/760b85220489f69855e6df78a6d1dad5873f8bf6";
  };

  outputs = {
    self,
    nixpkgs,
  }: let
    # Nixpkgs 26.11 (devenv-nixpkgs/760b852) dropped x86_64-darwin.
    systems = [
      "aarch64-darwin"
      "aarch64-linux"
      "x86_64-linux"
    ];
    forAllSystems = nixpkgs.lib.genAttrs systems;

    cliManifest = builtins.fromJSON (builtins.readFile ./packages/cli/package.json);
    scriptcVersion = cliManifest.version;

    allowedTargets = builtins.concatStringsSep "," [
      "arm64-apple-macosx14.0.0"
      "x86_64-apple-macosx14.0.0"
      "x86_64-unknown-linux-gnu"
      "aarch64-unknown-linux-gnu"
      "x86_64-unknown-linux-musl"
      "aarch64-unknown-linux-musl"
      "x86_64-pc-windows-msvc"
      "wasm32-unknown-wasi"
      "wasm32-unknown-unknown"
      "arm64-apple-ios15.0.0"
      "arm64-apple-ios15.0.0-simulator"
      "aarch64-unknown-linux-android26"
    ];

    platformMeta = {
      aarch64-darwin = {
        llvmPkg = "llvm-darwin-arm64";
        runtimePkg = "runtime-darwin-arm64";
        helperArch = "arm64";
        defaultTarget = "arm64-apple-macosx14.0.0";
        defaultDataLayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32";
        comptimePlatform = "darwin";
        comptimeArgs = ["-arch" "arm64" "-mmacosx-version-min=14.0"];
        runtimeBuildScript = "packages/runtime-darwin-arm64/scripts/build.mjs";
        runtimeConfig = null;
      };
      x86_64-darwin = {
        llvmPkg = "llvm-darwin-x64";
        runtimePkg = "runtime-darwin-x64";
        helperArch = "x86_64";
        defaultTarget = "x86_64-apple-macosx14.0.0";
        defaultDataLayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128";
        comptimePlatform = "darwin";
        comptimeArgs = ["-arch" "x86_64" "-mmacosx-version-min=14.0"];
        runtimeBuildScript = "packages/runtime-darwin-x64/scripts/build.mjs";
        runtimeConfig = null;
      };
      x86_64-linux = {
        llvmPkg = "llvm-linux-x64-gnu";
        runtimePkg = "runtime-linux-x64-gnu";
        helperArch = "x86_64";
        defaultTarget = "x86_64-unknown-linux-gnu";
        defaultDataLayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128";
        comptimePlatform = "linux";
        comptimeArgs = [];
        runtimeBuildScript = null;
        runtimeConfig = {
          platform = "linux";
          runtimeDefines = ["_GNU_SOURCE"];
          threadArgs = ["-pthread"];
          target = {
            name = "linux-x64-gnu";
            llvm_triple = "x86_64-unknown-linux-gnu";
            architecture = "x64";
            object_format = "elf";
            minimum_os = "glibc 2.34";
          };
          compiler = "clang";
          compilerArgs = [];
          archiver = "ar";
          archiverArgs = [];
          targetArgs = ["-target" "x86_64-unknown-linux-gnu"];
          compileFlags = ["-ffunction-sections" "-fdata-sections"];
          icu = false;
          systemLibraries = [
            {
              name = "m";
              predicate = true;
            }
            {
              name = "gcc_eh";
              predicate = true;
            }
          ];
        };
      };
      aarch64-linux = {
        llvmPkg = "llvm-linux-arm64-gnu";
        runtimePkg = "runtime-linux-arm64-gnu";
        helperArch = "arm64";
        defaultTarget = "aarch64-unknown-linux-gnu";
        defaultDataLayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32";
        comptimePlatform = "linux";
        comptimeArgs = [];
        runtimeBuildScript = null;
        runtimeConfig = {
          platform = "linux";
          runtimeDefines = ["_GNU_SOURCE"];
          threadArgs = ["-pthread"];
          target = {
            name = "linux-arm64-gnu";
            llvm_triple = "aarch64-unknown-linux-gnu";
            architecture = "arm64";
            object_format = "elf";
            minimum_os = "glibc 2.34";
          };
          compiler = "clang";
          compilerArgs = [];
          archiver = "ar";
          archiverArgs = [];
          targetArgs = ["-target" "aarch64-unknown-linux-gnu"];
          compileFlags = ["-ffunction-sections" "-fdata-sections"];
          icu = false;
          systemLibraries = [
            {
              name = "m";
              predicate = true;
            }
            {
              name = "gcc_eh";
              predicate = true;
            }
          ];
        };
      };
    };
  in {
    packages = forAllSystems (system: let
      pkgs = nixpkgs.legacyPackages.${system};
      lib = pkgs.lib;
      meta = platformMeta.${system};

      # scriptc's codegen helper links LLVM 23.1.3 EXACT and validates
      # version.llvm_version === "23.1.3" at startup.
      llvmPackages = pkgs.llvmPackages_23;
      clangStdenv = llvmPackages.stdenv;
      node = pkgs.nodejs_24;
      pnpm = pkgs.pnpm_11;

      darwinBuildInputs = lib.optionals clangStdenv.hostPlatform.isDarwin [
        pkgs.apple-sdk_15
      ];

      # 1. Native LLVM 23.1.3 codegen helper + QuickJS-ng comptime evaluator.
      llvmHelperSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./native/llvm-codegen
          ./packages/runtime/src
          ./packages/runtime/vendor/quickjs-ng
        ];
      };

      llvmHelper = clangStdenv.mkDerivation {
        pname = "scriptc-llvm-helper";
        version = scriptcVersion;
        src = llvmHelperSrc;

        nativeBuildInputs = [
          pkgs.cmake
          pkgs.ninja
          pkgs.pkg-config
          node
        ];

        buildInputs =
          [
            llvmPackages.llvm
            pkgs.zstd
            pkgs.zlib
            pkgs.libxml2
            pkgs.ncurses
            pkgs.libffi
          ]
          ++ darwinBuildInputs;

        dontUseCmakeConfigure = true;

        buildPhase = ''
          runHook preBuild

          cmake \
            -S native/llvm-codegen \
            -B build-helper \
            -G Ninja \
            -DLLVM_DIR="${llvmPackages.llvm.dev}/lib/cmake/llvm" \
            -DSCRIPTC_PACKAGE_VERSION="${scriptcVersion}" \
            -DSCRIPTC_HELPER_ARCH="${meta.helperArch}" \
            -DSCRIPTC_DEFAULT_TARGET="${meta.defaultTarget}" \
            -DSCRIPTC_DEFAULT_DATA_LAYOUT="${meta.defaultDataLayout}" \
            -DSCRIPTC_TARGET_BACKENDS="AArch64;X86;WebAssembly" \
            -DSCRIPTC_ALLOWED_TARGETS="${allowedTargets}" \
            -DCMAKE_BUILD_TYPE=Release

          cmake --build build-helper --target scriptc-llvm-codegen -j "$NIX_BUILD_CORES"

          node --input-type=module -e '
            import { buildComptimeEvaluator } from "./native/llvm-codegen/comptime/build.mjs";
            buildComptimeEvaluator({
              compiler: ["clang", ...${builtins.toJSON meta.comptimeArgs}],
              platform: ${builtins.toJSON meta.comptimePlatform},
              build: "build-comptime",
              output: "build-comptime/scriptc-comptime",
            });
          '

          runHook postBuild
        '';

        installPhase = ''
          runHook preInstall

          install -Dm755 build-helper/scriptc-llvm-codegen "$out/bin/scriptc-llvm-codegen"
          install -Dm755 build-comptime/scriptc-comptime "$out/bin/scriptc-comptime"

          runHook postInstall
        '';

        doInstallCheck = true;
        installCheckPhase = ''
          runHook preInstallCheck
          "$out/bin/scriptc-llvm-codegen" version --format=json | node --input-type=module -e '
            import { readFileSync } from "node:fs";
            const v = JSON.parse(readFileSync(0, "utf8"));
            if (v.protocol_version !== "1" || v.llvm_version !== "23.1.3" || v.scriptc_package_version !== ${builtins.toJSON scriptcVersion}) {
              throw new Error("unexpected helper identity: " + JSON.stringify(v));
            }
          '
          runHook postInstallCheck
        '';
      };

      # 2. Precompiled runtime pack for the host platform (built offline from
      #    vendored C sources using pinned Nix clang 23.1.3 + llvm-helper).
      runtimePackSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./packages/runtime
          ./packages/runtime-pack-common
          (./packages + "/${meta.runtimePkg}")
        ];
      };

      runtimePack = clangStdenv.mkDerivation {
        pname = "scriptc-${meta.runtimePkg}";
        version = scriptcVersion;
        src = runtimePackSrc;

        hardeningDisable = [ "stackprotector" "zerocallusedregs" ];

        nativeBuildInputs = [
          node
          llvmPackages.llvm
          llvmPackages.bintools
        ];

        buildInputs = darwinBuildInputs;

        dontConfigure = true;

        buildPhase = ''
          runHook preBuild

          export SCRIPTC_LLVM_CODEGEN="${llvmHelper}/bin/scriptc-llvm-codegen"
          export CC="${llvmPackages.clang}/bin/clang"
          export AR="${llvmPackages.bintools}/bin/ar"

          ${
            if meta.runtimeBuildScript != null
            then ''
              node ${meta.runtimeBuildScript}
            ''
            else ''
              export SCRIPTC_RUNTIME_PACK_ROOT="$PWD/packages/${meta.runtimePkg}"
              export SCRIPTC_RUNTIME_PACK_CONFIG=${lib.escapeShellArg (builtins.toJSON meta.runtimeConfig)}
              node packages/runtime-pack-common/scripts/build.mjs
            ''
          }

          if [ -f "packages/${meta.runtimePkg}/scripts/verify.mjs" ]; then
            node "packages/${meta.runtimePkg}/scripts/verify.mjs"
          fi

          runHook postBuild
        '';

        installPhase = ''
          runHook preInstall

          mkdir -p "$out"
          cp -r "packages/${meta.runtimePkg}/artifacts" "$out/artifacts"
          cp "packages/${meta.runtimePkg}/runtime-pack.json" "$out/runtime-pack.json"

          runHook postInstall
        '';
      };

      # 3. Full scriptc compiler + CLI package, built offline from workspace sources.
      pnpmManifestFileset = lib.fileset.unions [
        ./package.json
        ./pnpm-lock.yaml
        ./pnpm-workspace.yaml
        ./patches
        (lib.fileset.fileFilter (file: file.name == "package.json") ./packages)
        (lib.fileset.fileFilter (file: file.name == "package.json") ./internal)
        (lib.fileset.fileFilter (file: file.name == "package.json") ./tests/fixtures/effect4)
        (lib.fileset.fileFilter (file: file.name == "package.json") ./tests/fixtures/hono-starter)
      ];

      pnpmDepsSrc = lib.fileset.toSource {
        root = ./.;
        fileset = pnpmManifestFileset;
      };

      scriptcSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          pnpmManifestFileset
          ./tsconfig.base.json
          ./packages
        ];
      };

      pnpmDeps = pkgs.fetchPnpmDeps {
        pname = "scriptc";
        version = scriptcVersion;
        src = pnpmDepsSrc;
        pnpm = pnpm;
        fetcherVersion = 4;
        pnpmWorkspaces = ["./packages/*"];
        hash = "sha256-6AsSQk8eSCyHpsU+2VnsfV5snEUMZaI7hwEGFsdsg2M=";
      };

      scriptc = pkgs.stdenvNoCC.mkDerivation {
        pname = "scriptc";
        version = scriptcVersion;
        src = scriptcSrc;

        inherit pnpmDeps;
        pnpmWorkspaces = ["./packages/*"];

        nativeBuildInputs = [
          node
          pnpm
          pkgs.pnpmConfigHook
        ];

        buildPhase = ''
          runHook preBuild

          pnpm -r --filter "./packages/*" run build

          runHook postBuild
        '';

        installPhase = ''
          runHook preInstall

          local dest="$out/libexec/scriptc"
          mkdir -p "$dest/packages" "$out/bin"

          cp package.json pnpm-workspace.yaml "$dest/"
          cp -R node_modules "$dest/node_modules"

          for pkg in \
            cli \
            compiler \
            experimental \
            node \
            runtime \
            threads \
            types \
            ${meta.llvmPkg} \
            ${meta.runtimePkg}; do
            cp -R "packages/$pkg" "$dest/packages/$pkg"
          done

          # Wire the Nix-built LLVM helper and runtime pack into their workspace packages.
          rm -rf "$dest/packages/${meta.llvmPkg}/bin"
          ln -s "${llvmHelper}/bin" "$dest/packages/${meta.llvmPkg}/bin"

          rm -rf "$dest/packages/${meta.runtimePkg}/artifacts" "$dest/packages/${meta.runtimePkg}/runtime-pack.json"
          ln -s "${runtimePack}/artifacts" "$dest/packages/${meta.runtimePkg}/artifacts"
          ln -s "${runtimePack}/runtime-pack.json" "$dest/packages/${meta.runtimePkg}/runtime-pack.json"

          # Remove pnpm workspace symlinks pointing to non-host optional platform packages.
          find "$dest" -type l ! -exec test -e {} \; -delete

          # Wrap scriptc with pinned Node 24 and Nix LLVM 23.1.3 toolchain on PATH,
          # while honoring explicit user overrides for SCRIPTC_CC and SCRIPTC_LINKER.
          cat > "$out/bin/scriptc" <<EOF
          #!${pkgs.runtimeShell}
          set -euo pipefail
          export PATH="${llvmPackages.clang}/bin:${llvmPackages.llvm}/bin:${llvmPackages.lld}/bin:${llvmPackages.bintools}/bin:\$PATH"
          export SCRIPTC_CC="\''${SCRIPTC_CC:-clang}"
          export SCRIPTC_LINKER="\''${SCRIPTC_LINKER:-${llvmPackages.clang}/bin/clang}"
          exec "${node}/bin/node" "$dest/packages/cli/dist/bootstrap.js" "\$@"
          EOF
          chmod 755 "$out/bin/scriptc"

          runHook postInstall
        '';

        meta = {
          description = "Compile ordinary TypeScript and JavaScript to small, fast native executables and WebAssembly modules";
          homepage = "https://scriptc.dev";
          license = lib.licenses.asl20;
          mainProgram = "scriptc";
          platforms = systems;
        };
      };
    in {
      inherit scriptc;
      default = scriptc;
      llvm-helper = llvmHelper;
      runtime-pack = runtimePack;
    });

    devShells = forAllSystems (system: let
      pkgs = nixpkgs.legacyPackages.${system};
      llvmPackages = pkgs.llvmPackages_23;
    in {
      default = pkgs.mkShell {
        packages =
          [
            pkgs.nodejs_24
            pkgs.pnpm_11
            llvmPackages.clang
            llvmPackages.llvm
            llvmPackages.lld
            pkgs.cmake
            pkgs.ninja
            pkgs.pkg-config
            pkgs.zstd
            pkgs.zlib
          ]
          ++ pkgs.lib.optionals pkgs.stdenv.isDarwin [
            pkgs.apple-sdk_15
          ];

        LLVM_DIR = "${llvmPackages.llvm.dev}/lib/cmake/llvm";
      };
    });

    checks = forAllSystems (system: let
      pkgs = nixpkgs.legacyPackages.${system};
      scriptcPkg = self.packages.${system}.scriptc;
    in {
      smoke = pkgs.runCommand "scriptc-smoke-check" {} ''
        export HOME="$TMPDIR/home"
        mkdir -p "$HOME" "$TMPDIR/work/node_modules/@scriptc"
        ln -s "${scriptcPkg}/libexec/scriptc/packages/types" "$TMPDIR/work/node_modules/@scriptc/types"
        ln -s "${scriptcPkg}/libexec/scriptc/packages/experimental" "$TMPDIR/work/node_modules/@scriptc/experimental"

        cat > "$TMPDIR/work/smoke.ts" <<'EOF'
        import type { CheckFree, Int32, NoThrow, UInt64 } from "@scriptc/types";
        import { popcnt64, ctz64, probeEnabled, probeFire } from "@scriptc/experimental";

        class Holder {
          readonly lo: Int32;
          readonly hi: Int32;
          constructor(v: UInt64) {
            this.lo = Number(v & 0xffffffffn) | 0;
            this.hi = Number((v >> 32n) & 0xffffffffn) | 0;
          }
        }

        function sumUnboxed(buf: Uint32Array, seed: UInt64): CheckFree<NoThrow<UInt64>> {
          let acc: UInt64 = seed;
          for (let i: Int32 = 0; i < 4; i++) {
            acc = acc + BigInt(buf[i]!);
          }
          return acc;
        }

        const arr = new Uint32Array([10, 20, 30, 40]);
        const h = new Holder(0x0102030405060708n);
        const total: UInt64 = sumUnboxed(arr, 0x0102030405060708n);
        const bits: Int32 = popcnt64(total);
        const tz: Int32 = ctz64(total);
        const enabled: Int32 = probeEnabled("scriptc_smoke", "tick");
        if (enabled !== 0) {
          probeFire("scriptc_smoke", "tick", bits, total);
        }
        console.log(`lo=''${h.lo} hi=''${h.hi} total=''${total} bits=''${bits} tz=''${tz} probe=''${enabled}`);
        EOF

        "${scriptcPkg}/bin/scriptc" --version
        "${scriptcPkg}/bin/scriptc" build "$TMPDIR/work/smoke.ts" \
          -o "$TMPDIR/smoke-bin" \
          --tier static-only \
          --optimization speed
        actual="$("$TMPDIR/smoke-bin")"
        expected="lo=84281096 hi=16909060 total=72623859790382956 bits=16 tz=2 probe=0"
        if [ "$actual" != "$expected" ]; then
          echo "smoke output mismatch: got '$actual', expected '$expected'" >&2
          exit 1
        fi
        printf '%s\n' "$actual" > "$out"
      '';
    });
  };
}
