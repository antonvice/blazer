#!/bin/bash
# Capture a two-position decode from a real request and compare against ggml.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?expected a new directory}
mkdir "$d"
d=$(cd "$d" && pwd)
mojo=${MOJO_GPU:-.cache/max/bin/mojo}
"$mojo" --version > "$d/compiler.txt"
unset DYLD_LIBRARY_PATH
flags=(-std=c++17 -O3 -I.cache/llama-src/ggml/include -I.cache/llama-src/include
       -I.cache/llama-src/vendor/nlohmann -L.cache/stock-bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/stock-bin")
clang++ experiments/metal_profile.cpp "${flags[@]}" -lllama -o "$d/capture"
clang++ -dynamiclib experiments/ffn_stock.cpp "${flags[@]}" -Wl,-install_name,"$d/stock.dylib" -o "$d/stock.dylib"
"$mojo" build --target-accelerator=apple-m4 -O3 experiments/m4_verify.mojo -Xlinker "$d/stock.dylib" -o "$d/verify"
jq -ec 'select(.arm=="stock" and .task=="explain" and .round==1)' results/4b-draft/requests.jsonl |
    "$d/capture" .cache/models/Qwen3.5-4B-Q4_K_M.gguf "$d" --pair > "$d/capture.json" 2>"$d/capture.log"
(cd "$d" && shasum -a 256 gate.q4k up.q4k input.f32 swiglu.f32 > tensors.sha256)
for i in {1..6}; do
    "$d/verify" "$d" "${@:2}" > "$d/run-$i.txt" 2>"$d/run-$i.log"
done
