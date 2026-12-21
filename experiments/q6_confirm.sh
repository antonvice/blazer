#!/bin/bash
# Repeat only the selected pair on three other real captures in forward and reverse order.
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(cd "${1:?screen directory}" && pwd)
model=.cache/models/Qwen3.5-4B-Q4_K_M.gguf
unset DYLD_LIBRARY_PATH LAB_Q6 LAB_Q6_FIRST LAB_Q6_TRACE
for task in edit extract config; do
    mkdir "$d/$task"
    jq -ec --arg task "$task" 'select(.arm=="stock" and .task==$task and .round==1)' results/4b-draft/requests.jsonl |
        "$d/capture" "$model" "$d/$task" --q6 >"$d/$task/capture.json" 2>"$d/$task/capture.log"
done
i=0
for task in edit extract config config extract edit; do
    i=$((i+1))
    DYLD_LIBRARY_PATH="$d/metal" "$d/bench" "$model" "$d/$task" confirm >"$d/c$i.txt" 2>"$d/c$i.log"
    grep -q '^LAB_Q6 four ' "$d/c$i.log"
    [[ $(wc -l <"$d/c$i.txt") -eq 80 ]]
done
