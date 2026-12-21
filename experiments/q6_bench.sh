#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?new directory}
mkdir "$d"
d=$(cd "$d" && pwd)
unset DYLD_LIBRARY_PATH LAB_Q6 LAB_Q6_FIRST LAB_Q6_TRACE
node experiments/build_q6.mjs "$d/metal"
model=.cache/models/Qwen3.5-4B-Q4_K_M.gguf
flags=(-O3 -std=c++17 -I.cache/llama-src/ggml/include -I.cache/llama-src/include -I.cache/llama-src/vendor/nlohmann)
clang++ "${flags[@]}" experiments/metal_profile.cpp -L.cache/stock-bin -lggml -lggml-base -lllama -Wl,-rpath,"$PWD/.cache/stock-bin" -o "$d/capture"
clang++ "${flags[@]}" experiments/q6_bench.cpp -L.cache/native/build/bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/native/build/bin" -o "$d/bench"
jq -ec 'select(.arm=="stock" and .task=="explain" and .round==1)' results/4b-draft/requests.jsonl |
    "$d/capture" "$model" "$d" --q6 >"$d/capture.json" 2>"$d/capture.log"
for i in {1..4}; do
    DYLD_LIBRARY_PATH="$d/metal" "$d/bench" "$model" "$d" >"$d/$i.txt" 2>"$d/$i.log"
    for variant in pair4 pair2 tiled single four narrow compact first; do grep -q "^LAB_Q6 $variant " "$d/$i.log"; done
    [[ $(wc -l <"$d/$i.txt") -eq 300 ]]
done
bash experiments/q6_confirm.sh "$d"
