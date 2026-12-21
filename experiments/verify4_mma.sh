#!/bin/bash
# Follow-up only. Keep the long-run selection frozen and reuse old captures.
set -euo pipefail
cd "$(dirname "$0")/.."
src=${1:?original benchmark directory}
out=${2:?results directory}
b="$src/mma"
mkdir -p "$b"
unset LAB_V4_HEAD LAB_V4_FFN LAB_V4_TRACE LAB_V4_CONFIRM DYLD_LIBRARY_PATH
if [[ ! -s $b/metal/libggml-metal.1.dylib ]]; then node experiments/build_verify4.mjs "$b/metal" mma; fi
clang++ -O3 -std=c++17 -I.cache/llama-src/ggml/include -I.cache/llama-src/include -I.cache/llama-src/vendor/nlohmann \
    experiments/q6_bench.cpp -L.cache/native/build/bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/native/build/bin" -o "$b/bench"
for task in explain edit extract config; do
    d="$b/$task-head"
    mkdir -p "$d"
    cp "$src/$task-head/"{input.f32,logits.f32,capture.json} "$d/"
    if [[ $task == extract ]]; then
        node experiments/verify4_screen.mjs "$b" "$out" select mma
        LAB_V4_CONFIRM=$(jq -er '.head.selected' "$out/mma.json")
        export LAB_V4_CONFIRM
    fi
    LAB_V4_MMA=1 DYLD_LIBRARY_PATH="$PWD/$b/metal" "$b/bench" .cache/models/Qwen3.5-4B-Q4_K_M.gguf "$d" four \
        >"$d/times" 2>"$d/checks" || { tail -15 "$d/checks"; exit 1; }
done
node experiments/verify4_screen.mjs "$b" "$out" confirm mma

# Keep post-study validation independent from the frozen 30-prompt selection.
export FOUR_HEAD="$(jq -er '.head.selected' "$out/mma.json")" KV_DIR="$PWD/.cache/traffic/kv"
unset FOUR_FFN
bash experiments/inline_parity.sh "$b/parity" "$b/metal" "$src/snap" four
node experiments/verify4_parity.mjs "$b/parity" "$out/mma-parity.json" "$FOUR_HEAD"
export FOUR_FFN="$(jq -er '.ffn.selected' "$out/operators.json")" LAB_WARM_INPUT="$src/warm.json" STAGE_DIR="$PWD/.cache/m4-study/probe1/stages"
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/calibrate" "$b/metal" verify4 3 32
cp -R "$src/render" "$b/render"
cp "$out/prompts.json" "$b/"
jq -s '.[0] + .[1]' "$out/operators.json" "$out/mma.json" > "$b/operators.json"
node experiments/verify30_stats.mjs "$b" "$b" calibrate
cp "$b/calibration.json" "$out/mma-calibration.json"
