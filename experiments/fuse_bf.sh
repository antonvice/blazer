#!/bin/bash
# Each engine runs alone. Rotate both engine and prompt order.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:-.cache/fuse}
export LAB_PROMPT_IDS=1 LLAMA_ARG_CTX_CHECKPOINTS=0 LAB_WARM_INPUT="$b/warm.json"
jq '.long' research/sustained/inputs.json > "$LAB_WARM_INPUT"
PROMPTS="$b/chats.json" LAB_RENDER_ONLY=1 bash experiments/conversation.sh "$b/render" stock-q4 1 64
node experiments/polyglot_ids.mjs "$b/render/prompts.json"
for r in 1 2; do
    dir="$b/bf$r"
    mkdir "$dir"
    export PROMPTS="$dir/prompts.json"
    jq --arg r "$r" 'if $r=="1" then . else to_entries|reverse|from_entries end' "$b/render/prompts.json" > "$PROMPTS"
    arms=(max-bf16 native-bf16)
    if [[ $r == 2 ]]; then arms=(native-bf16 max-bf16); fi
    for arm in "${arms[@]}"; do
        date -u
        bash experiments/conversation.sh "$dir" "$arm" 1 64
    done
done
