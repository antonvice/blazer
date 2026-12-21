#!/bin/bash
# Use older requests only for the operator screen, parity and selection.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?benchmark directory}
out=${2:?result directory}
mkdir -p "$b" "$out"
unset DYLD_LIBRARY_PATH LAB_V4_HEAD LAB_V4_FFN LAB_V4_TRACE LAB_V4_CONFIRM LAB_V4_MMA
model=.cache/models/Qwen3.5-4B-Q4_K_M.gguf
if [[ ! -s $b/metal/libggml-metal.1.dylib ]]; then node experiments/build_verify4.mjs "$b/metal"; fi
if [[ ! -s $b/snap/libllama-server-impl.dylib ]]; then node experiments/build_snapshots.mjs "$b/snap" traffic; fi
flags=(-O3 -std=c++17 -I.cache/llama-src/ggml/include -I.cache/llama-src/include -I.cache/llama-src/vendor/nlohmann)
clang++ "${flags[@]}" experiments/metal_profile.cpp -L.cache/stock-bin -lggml -lggml-base -lllama -Wl,-rpath,"$PWD/.cache/stock-bin" -o "$b/capture"
clang++ "${flags[@]}" experiments/q6_bench.cpp -L.cache/native/build/bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/native/build/bin" -o "$b/bench"
for task in explain edit extract config; do
    if [[ $task == extract ]]; then
        node experiments/verify4_screen.mjs "$b" "$out" select
    fi
    for op in head ffn; do
        d="$b/$task-$op"
        mkdir -p "$d"
        capture=--four
        bench=four-ffn
        if [[ $op == head ]]; then capture=--q6-four; bench=four; fi
        jq -ec --arg task "$task" 'select(.arm=="stock" and .task==$task and .round==1)' results/4b-draft/requests.jsonl |
            "$b/capture" "$model" "$d" "$capture" > "$d/capture.json" 2>"$d/capture.log" || { tail -6 "$d/capture.log"; exit 1; }
        if [[ $task == extract || $task == config ]]; then
            LAB_V4_CONFIRM=$(jq -er --arg op "$op" '.[$op].selected' "$out/operators.json")
            export LAB_V4_CONFIRM
        fi
        echo "Measuring $task $op ${LAB_V4_CONFIRM:-screen}"
        DYLD_LIBRARY_PATH="$PWD/$b/metal" "$b/bench" "$model" "$d" "$bench" >"$d/times" 2>"$d/checks" || { tail -12 "$d/checks"; exit 1; }
    done
done
node experiments/verify4_screen.mjs "$b" "$out" confirm
