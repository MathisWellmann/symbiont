{
  description = "Flake for symbiont";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay.url = "github:oxalica/rust-overlay";
    flake-utils.url = "github:numtide/flake-utils";
    # Provides `dsh` (DeepSeek Harness), the agent harness the CI PR reviewers
    # run headless (.github/workflows/review.yml + .github/scripts/dsh-review.sh).
    # Pinned to the rev nexus uses (dsh 0.2.2): the cordis review config in
    # dsh-review.sh targets that series' plugin ids and Qwen4 chat-template
    # kwargs, so the harness version must match the config.
    llm-agents.url = "github:numtide/llm-agents.nix/a59764a6424689d67c1bd9070fd48afa44a47ee0";
  };
  nixConfig = {
    extra-substituters = [
      "https://cache.nixos-cuda.org"
      # llm-agents (the `dsh` harness the CI reviewers run) is published here,
      # so CI fetches it instead of building it from source on the runner.
      "https://cache.numtide.com"
    ];
    extra-trusted-public-keys = [
      "cache.nixos-cuda.org:74DUi4Ye579gUqzH4ziL9IyiJBlDpMRn9MBN8oNan9M="
      "niks3.numtide.com-1:DTx8wZduET09hRmMtKdQDxNNthLQETkc/yaX7M4qK0g="
    ];
  };

  outputs = {
    nixpkgs,
    rust-overlay,
    llm-agents,
    ...
  }: let
    overlays = [(import rust-overlay)];
    system = "x86_64-linux";
    pkgs = import nixpkgs {
      inherit system overlays;
      config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
    rust = pkgs.rust-bin.selectLatestNightlyWith (
      toolchain:
        toolchain.default.override {
          extensions = [
            "rust-src"
            "rust-analyzer"
            "miri"
          ];
          targets = ["x86_64-unknown-linux-gnu"];
        }
    );
    cargo-upgrades = pkgs.callPackage ./nix/cargo-upgrades.nix {};

    buildInputs = with pkgs; [
      fontconfig
      liberation_ttf
      pkg-config
      rust
    ];
    cuda_inputs = with pkgs; [
      cudatoolkit
    ];
    egui_inputs = with pkgs; [
      wayland
      libxkbcommon
      libGL
      # Vulkan loader (libvulkan.so.1) is dlopen'ed by wgpu; the driver ICDs
      # under /run/opengl-driver are useless without it on LD_LIBRARY_PATH.
      vulkan-loader
    ];
    lsps = with pkgs; [
      marksman # Markdown LSP
      markdown-oxide
      nixd
    ];
    tooling = with pkgs; [
      cargo-nextest
      cargo-flamegraph
      cargo-machete
      cargo-udeps
      cargo-tarpaulin
      cargo-mutants
      cargo-llvm-cov
      cargo-watch
      cargo-upgrades
      taplo # Toml toolkit with formatter
      yamlfmt
      mermaid-cli
      devenv
      zola
      llama-cpp
      vulkan-tools # vulkaninfo, for debugging adapter discovery
    ];
    nix_tools = with pkgs; [
      alejandra # Nix code formatter
      deadnix # Dead code detection for nix
      statix # Highlights nix antipatterns
    ];
  in {
    devShells.${system} = {
      default = pkgs.mkShell {
        buildInputs =
          buildInputs
          ++ cuda_inputs
          ++ egui_inputs
          ++ lsps
          ++ tooling
          ++ nix_tools;
        RUST_BACKTRACE = "1";
        RUST_LOG = "info";
        LD_LIBRARY_PATH = "${pkgs.lib.makeLibraryPath (
          buildInputs
          ++ cuda_inputs
          ++ egui_inputs
        )}:/run/opengl-driver/lib";
        CUDA_PATH = "${pkgs.cudatoolkit}";
      };
      zola = pkgs.mkShell {
        buildInputs = [pkgs.zola];
      };
      # Minimal shell for the AI PR review workflow
      # (.github/workflows/review.yml): the `dsh` harness the reviewers run
      # headless, plus the helpers its scripts call (jq, curl).
      review = pkgs.mkShell {
        buildInputs = with pkgs; [
          llm-agents.packages.${pkgs.stdenv.hostPlatform.system}.dsh
          jq
          curl
        ];
      };
    };
  };
}
