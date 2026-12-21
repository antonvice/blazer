# Reproducing the Uzu checks

Use the lab root on Apple Silicon. [Prepare the original Mirai checkpoint and converted split model](../uzu/REPRODUCE.md) first. Keep the same split checkpoint in both servers. Rebuild the prompts with `node experiments/fuse_inputs.mjs .cache/uzu` using the [pinned OpenAssistant pages](../fuse/REPRODUCE.md). Use a fresh destination for each run.

## Source and contribution

The [small patch](conv-scratch.patch) targets [main at a7f4062](https://github.com/trymirai/uzu/tree/a7f4062c007b1555d3096a3d03311beb34f7e6f6). Read [Uzu’s contribution rules](https://github.com/trymirai/uzu/blob/main/.github/CONTRIBUTING.md) before submitting. Review the code and write the title and description yourself. First-time contributors must include their acknowledgment at the end of the description.

```bash
git clone https://github.com/trymirai/uzu.git .cache/uzu-pr
git -C .cache/uzu-pr checkout a7f4062c007b1555d3096a3d03311beb34f7e6f6
git -C .cache/uzu-pr apply "$PWD/research/uzu-upstream/conv-scratch.patch"
git -C .cache/uzu-pr diff --check
(
  cd .cache/uzu-pr
  export MACOSX_DEPLOYMENT_TARGET=26.0 RUSTC=$(rustup which --toolchain nightly rustc)
  rustup run nightly cargo test --locked -p uzu-engine --lib --no-default-features --features cpu -j 3 -- delta_net
)
```

Run the standalone open-trellis kernel experiment on M4. It uses the original upstream shader body. The wrapper supplies a single token, full tiles and no gathered rows. The sweep holds 16 output rows per threadgroup constant and varies SIMD groups inversely with row reuse. The original four-row configuration uses four SIMD groups. For each matrix, use its real code tape, row scales and codebook, plus a deterministic synthetic INT8 activation. All three outputs are checked byte for byte, including warmups. Two warmup rounds precede 24 timed rounds in all six permutations. Each measurement covers 129 packed matrices, 1,380,352 BF16 outputs. The experiment excludes the rest of the graph, tokenizer and server.

```bash
bash research/uzu-upstream/rows.sh > rows-local.jsonl
```

## Matched release builds

Use the older release for full-server tests on macOS 26. The tagged version supports Metal 4.0. Upstream main calls Metal 4.1 intrinsics in other kernels. A local attempt to lower only the compiler target failed on unavailable synchronization operations. Those edits are absent from the patch.

```bash
set -eu
mkdir -p .cache/uzu-contrib
git clone --branch 0.7.5 --depth 1 https://github.com/trymirai/uzu.git .cache/uzu-075
test "$(git -C .cache/uzu-075 rev-parse HEAD)" = b5f88d15920063dbfc3230415877550fd22b37b2
clang -O2 experiments/trellis_memory.c -o .cache/uzu-contrib/memory
(
  cd .cache/uzu-075
  export RUSTC=$(rustup which --toolchain nightly rustc)
  export CARGO_TARGET_DIR="$PWD/../uzu-pr/target"
  for variant in base scratch; do
    if [ "$variant" = scratch ]; then git apply ../../research/uzu-upstream/conv-scratch.patch; fi
    rustup run nightly cargo build --locked --release -p cli --no-default-features --features metal -j 3
    cp "$CARGO_TARGET_DIR/release/cli" "../uzu-contrib/$variant"
  done
)
node research/uzu-upstream/compare.mjs .cache/uzu-contrib/local.jsonl base scratch scratch base
node research/uzu-upstream/compare.mjs .cache/uzu-contrib/reverse.jsonl scratch base base scratch
```

The client starts a fresh process per block. It waits for exit before launching the next one. Each block has one short warmup followed by four fixed prompts with 32-token caps, greedy sampling and prefix reuse disabled. The post-response footprint, RSS and lifetime peak come from macOS process counters. Backend times come from Uzu's log, rounded to 10 ms for TTFT. Wall time includes loopback HTTP.

For the checked-in logs, verify every response pair and compute medians with the following command.

```bash
cd research/uzu-upstream
node analyze.mjs rows.jsonl requests.jsonl reverse.jsonl
```

Time saved is computed within each pair as 100 × (1 − candidate / baseline), then summarized by its median. Each log pairs launches 1 and 2, then 3 and 4. Warmups are excluded. One engine is loaded at a time.
