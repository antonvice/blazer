#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?profile folder}
lib=$(cd "${2:?library}" && pwd)
out=${3:?result folder}
unset LAB_SOLO LAB_STEP_TRACE
export DYLD_LIBRARY_PATH="$lib"
model=.cache/models/Qwen3.5-4B-Q4_K_M.gguf
for task in explain edit; do
    "$d/probe" "$model" 38 screen "$d/$task" 0000000 1111111 2222220 \
        < "$d/$task/in" > "$d/$task/screen.jsonl" 2> "$d/$task/screen.log"
done
node experiments/step_screen.mjs "$d" "$out" select
pick=$(jq -er .choice "$out/screen.json")
for task in extract config; do
    "$d/probe" "$model" 38 screen "$d/$task" 0000000 "$pick" \
        < "$d/$task/in" > "$d/$task/confirmation.jsonl" 2> "$d/$task/confirmation.log"
done
node experiments/step_screen.mjs "$d" "$out" confirm
