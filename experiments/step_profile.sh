#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?new directory}
mkdir "$d"
lib=.cache/native/build/bin
unset DYLD_LIBRARY_PATH
clang++ -O3 -std=c++17 -I.cache/native/llama-src/ggml/include -I.cache/native/llama-src/include \
  -I.cache/llama-src/vendor/nlohmann experiments/step_probe.cpp -L"$lib" -lggml -lggml-base -lllama \
  -Wl,-rpath,"$PWD/$lib" -o "$d/probe"
for task in explain edit extract config; do
    mkdir "$d/$task"
    jq -ce --arg task "$task" 'select(.arm=="stock" and .round==1 and .task==$task)' results/4b-draft/requests.jsonl > "$d/$task/in"
    for mode in save profile; do
        "$d/probe" .cache/models/Qwen3.5-4B-Q4_K_M.gguf 16 "$mode" "$d/$task" < "$d/$task/in" \
            > "$d/$task/$mode.jsonl" 2> "$d/$task/$mode.log"
    done
done
