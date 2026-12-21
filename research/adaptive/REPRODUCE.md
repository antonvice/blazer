# Reproduce on this Apple M4

Use the [native build and pinned GGUFs](../../README.md#build-and-reproduce-on-the-mac) and the [local MAX and BF16 setup](../4b-conversation/REPORT.md#reproduce-locally). Reuse the Q4_K gate capture from the [prompt study](../prompt/REPRODUCE.md#draft-depth-prompt-profiles-and-isolated-operators). All inference is offline. Build from the repository root with the pinned Mojo toolchains, Xcode Metal tools, Node, jq, Bash, curl and librsvg. Builds embed absolute paths. Use separate new directories for each build. No changes to the stock source tree are required.

## Build

The public CLI expects the existing compact libraries and the new policy in the directories below. Skip either overlay build if that exact build already exists. The command installing the CLI updates the executable used by `./qwen`.

```sh
set -eu
b=.cache/reproduce-adaptive
mkdir -p "$b/wide" "$b/results" .cache/adaptive .cache/traffic
export KV_DIR="$PWD/.cache/traffic/kv"
export POLICY_DIR="$PWD/.cache/adaptive/policy"
if [ ! -s "$KV_DIR/libllama.1.dylib" ]; then
  node experiments/build_shortlist.mjs "$KV_DIR" catchup
fi
if [ ! -s "$POLICY_DIR/libllama-common.1.dylib" ]; then
  node experiments/build_adaptive.mjs "$POLICY_DIR"
fi
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o "$b/qwen"
install -m 755 "$b/qwen" .cache/native/blazer
node experiments/build_prompt.mjs "$b/wide/metal" fused
bash experiments/adaptive_check.sh "$b/cli"
```

## Streaming comparisons

Free ports 18978 and 18982–18985. Run one study at a time. The loopback servers stop when the drivers exit. For the BF16 runs the client sends the same rendered prompts to each engine. The first stock run renders them with thinking disabled. The two orders place each engine at the same average position. MAX stays in the middle. These runs need one BF16 target resident. Q4 uses three resident servers for the new prompts and four for the separate first-text experiments.

```sh
export LLAMA_ARG_CTX_CHECKPOINTS=0 PROMPTS=experiments/adaptive_prompts.json
shasum -a 256 "$PROMPTS"
for arm in stock-bf16 max-bf16 mtp3-adaptive-bf16; do
  bash experiments/conversation.sh "$b/forward" "$arm" 1 24
done
bash experiments/m4_crossover.sh "$b/unseen" "$b/wide/metal" adaptive 3 24
mkdir "$b/reverse"
cp "$b/forward/prompts.json" "$b/reverse/prompts.json"
for arm in mtp3-adaptive-bf16 max-bf16 stock-bf16; do
  bash experiments/conversation.sh "$b/reverse" "$arm" 1 24
done
```

## Fused matrix and first text

Select the tile using only the isolated matrix measurements. The emitted name identifies the smallest median across the three per-length ratios to stock. All variants dequantize Q4_K directly into the multiply. The old prompt set here keeps selection and latency diagnostics separate from the 12 new prompts. Dispatch logs verify the selected kernel actually ran.

```sh
LAB_TEST_FUSED=1 bash experiments/prompt_ops.sh "$b/wide"
export TILE=$(node experiments/fused_stats.mjs "$b/wide" "$b/results")
bash experiments/prompt_profile.sh "$b/wide/stock"
LAB_FUSED="$TILE" LAB_PREFILL_TRACE=1 bash experiments/prompt_profile.sh "$b/wide/candidate" "$PWD/$b/wide/metal"
node experiments/fused_stats.mjs "$b/wide" "$b/results"
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/fused" "$b/wide/metal" fused 4 6
node experiments/adaptive_stats.mjs "$b" "$b/results" forward reverse unseen fused
node experiments/adaptive_plot.mjs "$b/results"
for f in q4 bf16 prompts fused; do
  rsvg-convert -w 1680 "$b/results/$f.svg" -o "$b/results/$f.png"
done
```

The scripts fail on missing requests, unequal output lengths, prompt reuse, inconsistent policy traces, skipped kernel dispatch or mismatched operator and final-logit bytes. The summary records text disagreements for every engine. Compare fresh measurements within their own runs. Absolute timings on a shared Mac can change substantially.
