# Reproducing the prompt and MTP study

Run locally on the M4 in the repository root. Follow the [native build instructions](../../README.md#build-and-reproduce-on-the-mac) and [4B model setup](../4b-conversation/REPORT.md#reproduce-locally). The study uses the pinned Release objects, stock binaries, Apple Metal tools, the local Mojo CLI compiler, MAX 26.7.0 with its Mojo 1.2.0 GPU compiler, Node 26, jq, curl, Bash and librsvg. All models are local. Provide room for four resident Q4 servers and an extra 2.81 GiB during the expansion experiment. No container or remote device is required.

Use a new folder. Run GPU workloads one at a time with loopback ports 18978, 18982–18985 and 18987 available. All builds use absolute paths to their Metal libraries. Rebuild the compact overlay against the matching native build if it is missing. The CLI looks for that exact folder.

```sh
set -eu
b=.cache/recheck-prompt
mkdir "$b" "$b/results"
export KV_DIR="$PWD/.cache/traffic/kv"
if [ ! -f "$KV_DIR/libllama.1.dylib" ]; then
    mkdir -p .cache/traffic
    node experiments/build_shortlist.mjs "$KV_DIR" catchup
fi
export STAGE_DIR="$PWD/$b/server"
node experiments/build_m4_probes.mjs "$STAGE_DIR" early
node experiments/build_prompt.mjs "$b/metal"
```

The server overlay is the same stage timer used in the previous Q6_K study. Early emission and the previous Q6_K kernel are disabled. The original lab run used the existing `.cache/q6/server` build for this timer. No changes are made to the stock sources.

## Draft depth, prompt profiles and isolated operators

```sh
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/chat" "$KV_DIR" depth 4 24
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$b/held" "$KV_DIR" depth 4 32

bash experiments/prompt_profile.sh "$b/stock"
LAB_ACT=4 LAB_DELTA=2 LAB_EXPAND=1 LAB_PREFILL_TRACE=1 \
    bash experiments/prompt_profile.sh "$b/candidate" "$PWD/$b/metal"
```

For the isolated operator test, reuse the existing first-layer Q4_K gate capture in `.cache/pipeline/tile2/gate.q4k`, or regenerate it from the saved explanation request.

```sh
mkdir "$b/capture"
clang++ -O3 -std=c++17 -I.cache/llama-src/ggml/include -I.cache/llama-src/include \
    -I.cache/llama-src/vendor/nlohmann experiments/metal_profile.cpp -L.cache/stock-bin \
    -lggml -lggml-base -lllama -Wl,-rpath,"$PWD/.cache/stock-bin" -o "$b/capture/run"
jq -ec 'select(.arm=="stock" and .task=="explain" and .round==1)' results/4b-draft/requests.jsonl |
    "$b/capture/run" .cache/models/Qwen3.5-4B-Q4_K_M.gguf "$b/capture" --pair
bash experiments/prompt_ops.sh "$b" "$b/capture/gate.q4k"
node experiments/prompt_profile.mjs "$b" "$b/results"
```

The profile uses two saved token arrays and the first 512 tokens of the [previous report](../q6/REPORT.md). Each pass starts with cleared memory and requests logits only at the last position. The operator test uses deterministic synthetic inputs and a real gate matrix, with 12 rotations for each eligible timed shape. For nonzero replay, it populates four pending slots and replays two to four of them. The test also exercises the snapshot-preserving fallback.

## Server experiments

```sh
PROMPTS=experiments/conversation.json LAB_WARM="$b/prompt/warm.json" \
    bash experiments/m4_crossover.sh "$b/prompt" "$b/metal" prompt 4 24
PROMPTS=experiments/m4_holdout.json LAB_WARM="$b/second/warm.json" \
    bash experiments/m4_crossover.sh "$b/second" "$b/metal" prompt 4 32

.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o "$b/qwen"
install -m 755 "$b/qwen" .cache/native/blazer
bash experiments/traffic_cli.sh "$b/cli"
PROMPTS=experiments/traffic_prompts.json bash experiments/m4_crossover.sh "$b/live" "$b/metal" public3 2 32
bash experiments/prompt_bf16.sh "$b"
PROMPTS=experiments/traffic_prompts.json bash experiments/m4_crossover.sh "$b/coverage" "$KV_DIR" coverage 2 32
node experiments/prompt_stats.mjs "$b" "$b/results" chat held prompt second live coverage
node experiments/prompt_plot.mjs "$b/results"
for f in profile depth first workloads engines; do
    rsvg-convert -w 1680 "$b/results/$f.svg" -o "$b/results/$f.png"
done
```

The BF16 block runs each server alone in forward and reverse order. It uses the same four second-set prompts as the Q4 tests. The draft head is the separate Q4_K_M file only in the MTP arm. The client requests 24 generated tokens each time. Run it in a clean directory for new measurements. The driver skips completed BF16 arms when resuming an interrupted block.
