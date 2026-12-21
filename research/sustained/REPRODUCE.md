# Reproduce the M4 study

Run from the workspace root. Use the [native Release and stock builds](../../README.md#build-and-reproduce-on-the-mac), the [Q4_K_M target and matching draft head](../q6/models.txt), and the [first-layer gate capture](../prompt/REPRODUCE.md#draft-depth-prompt-profiles-and-isolated-operators). Both local Mojo tools reported 1.2.0 (2016d0cd). The GPU build uses the M4 AIR ABI and Xcode Metal tools. Use Node 26, Bash, jq, curl and librsvg. Keep ports 18982–18984 free on loopback and run only one GPU job at a time. The scripts use the cached model files offline.

## Build and test the CLI

The following assumes a fresh native build and empty policy paths. If using the installed CLI here, keep its existing libraries and skip the builds. Each build needs a new output directory. Rebuild the overlays after changing the underlying native libraries.

```sh
set -eu
b=.cache/reproduce-sustained
mkdir -p "$b/results" .cache/traffic .cache/adaptive .cache/sustained
export KV_DIR="$PWD/.cache/traffic/kv"
policy=.cache/sustained/policy
if [ ! -s "$KV_DIR/libllama.1.dylib" ]; then
  node experiments/build_shortlist.mjs "$KV_DIR" catchup
fi
if [ ! -s .cache/adaptive/policy/libllama-common.1.dylib ]; then
  node experiments/build_adaptive.mjs .cache/adaptive/policy
fi
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o "$b/qwen"
install -m 755 "$b/qwen" .cache/native/blazer
```

The first long run used a pilot with separate cost estimates by width. The extra `pilot` build flag reproduces its decision rule. Skip this block on the installed setup. To regenerate the plots without repeating the pilot, reuse the local `.cache/sustained/long` directory for `$b/long`.

```sh
test ! -e "$policy"
node experiments/build_cost.mjs "$policy" pilot
PROMPTS=experiments/sustained_prompts.json bash experiments/m4_crossover.sh "$b/long" "$policy" sustained 3 512
mv "$policy" "$b/pilot-policy"
```

The public CLI uses the revised policy. The linked unit test exercises the actual Mojo score, timer feedback, partial acceptance, limits, retry and reset. The CLI test covers incompatible choices, a cap of two and a one-token request.

```sh
if [ ! -s "$policy/libllama-common.1.dylib" ]; then
  node experiments/build_cost.mjs "$policy"
fi
clang++ -std=c++17 experiments/cost_test.cpp "$policy/cost.o" -o "$b/check"
"$b/check"
bash experiments/adaptive_check.sh "$b/cli" cost
```

## Measure and verify

The isolated screen chooses a shared variant by the median of the three per-length median paired time ratios to stock. It always selects a shared variant for the server check, even when all three lose. Only that variant goes through the full-model logit comparison. The server check uses the same Metal library on both sides with the candidate disabled on the control. The longer runs use the public CLI and its ordinary Metal kernels.

```sh
node experiments/build_prompt.mjs "$b/metal" fused
LAB_TEST_SHARED=1 bash experiments/prompt_ops.sh "$b"
TILE=$(node experiments/fused_stats.mjs "$b" "$b/results" shared)
export TILE
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/shared" "$b/metal" shared 4 6
MILESTONES=1 REVERSE_ORDER=1 PROMPTS=experiments/sustained_prompts.json \
  bash experiments/m4_crossover.sh "$b/revised" "$policy" sustained 3 512
bash experiments/prompt_profile.sh "$b/stock"
LAB_FUSED="$TILE" LAB_PREFILL_TRACE=1 bash experiments/prompt_profile.sh "$b/candidate" "$PWD/$b/metal"
node experiments/fused_stats.mjs "$b" "$b/results" shared
node experiments/sustained_stats.mjs "$b" "$b/results" long revised shared
node experiments/sustained_plot.mjs "$b/results"
for f in repeated throughput segments policy tiles; do
  rsvg-convert -w 1680 "$b/results/$f.svg" -o "$b/results/$f.png"
done
```

The validators check cache misses, budgets, order balance, prompt lengths, output hashes, operator results, full-model logits, dispatches and the policy trace. Compare engines inside each run. Wall times vary with other activity on the Mac. The server scripts stop their own processes on exit.

## Follow-up layout

This second screen retests the register and shared controls alongside two layouts that place every 8 × 8 operand in contiguous shared memory. Select the better of the two new variants. Reuse the stock logits for the identical profile inputs.

```sh
d="$b/blocked"
mkdir -p "$d/results"
node experiments/build_prompt.mjs "$d/metal" fused
LAB_TEST_SHARED=blocked bash experiments/prompt_ops.sh "$d"
TILE=$(node experiments/fused_stats.mjs "$d" "$d/results" shared)
export TILE
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$d/shared" "$d/metal" shared 4 6
cp -R "$b/stock" "$d/stock"
LAB_FUSED="$TILE" LAB_PREFILL_TRACE=1 bash experiments/prompt_profile.sh "$d/candidate" "$PWD/$d/metal"
node experiments/fused_stats.mjs "$d" "$d/results" shared
node experiments/sustained_stats.mjs "$d" "$d/results" shared
node experiments/sustained_plot.mjs "$d/results"
rsvg-convert -w 1680 "$d/results/tiles.svg" -o "$d/results/tiles.png"
```
