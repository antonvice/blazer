#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?new profile folder}
mkdir "$out"
lib=.cache/stock-bin
if [[ -n ${2:-} ]]; then lib=.cache/native/build/bin; fi
clang++ -O3 -std=c++17 -I.cache/llama-src/ggml/include -I.cache/llama-src/include \
    -I.cache/llama-src/vendor/nlohmann experiments/prompt_profile.cpp -L"$lib" -lggml -lggml-base -lllama \
    -Wl,-rpath,"$PWD/$lib" -o "$out/profile"
DYLD_LIBRARY_PATH="${2:-}" "$out/profile" .cache/models/Qwen3.5-4B-Q4_K_M.gguf results/q6/inputs.json "$out" \
    > "$out/profile.jsonl" 2>"$out/profile.log"
test "$(wc -l < "$out/profile.jsonl")" -eq 12
