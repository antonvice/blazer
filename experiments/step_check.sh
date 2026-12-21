#!/bin/bash
# Only correctness checks enable the per-launch trace.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?profile folder}
lib=$(cd "${2:?library}" && pwd)
out=${3:?results}
export DYLD_LIBRARY_PATH="$lib" LAB_STEP_TRACE=1
winner=$(jq -er .winner "$out/confirmation.json")
for task in explain edit extract config; do
    for choice in 1111111 2222220 "$winner" 0002000; do
        LAB_SOLO="$choice" "$d/probe" .cache/models/Qwen3.5-4B-Q4_K_M.gguf 16 check "$d/$task" \
          < "$d/$task/in" > "$d/$task/$choice.jsonl" 2> "$d/$task/$choice.log"
    done
done
node experiments/step_check.mjs "$d" "$out" "$winner"
