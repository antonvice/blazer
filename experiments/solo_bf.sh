#!/bin/bash
# BF16 target vs BF16 target, no speculative decoding on either engine.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?fresh BF16 output folder}
mkdir "$b"
src=.cache/solo/render/prompts.json
if [[ ! -s $src ]]; then
  PROMPTS=.cache/solo/chats.json LAB_RENDER_ONLY=1 bash experiments/conversation.sh .cache/solo/render stock-q4 1 64
fi
node experiments/polyglot_ids.mjs "$src"
export LAB_PROMPT_IDS=1 LAB_WARM_INPUT="$b/warm.json" LLAMA_ARG_CTX_CHECKPOINTS=0
jq '.long' results/sustained/inputs.json > "$LAB_WARM_INPUT"
for block in 0 1; do
    d="$b/$block"
    mkdir "$d"
    export PROMPTS="$d/prompts.json"
    jq --argjson i "$block" 'to_entries|.[$i*8:($i+1)*8]|from_entries' "$src" > "$PROMPTS"
    engines=(max-bf16 native-bf16)
    if [[ $block == 1 ]]; then engines=(native-bf16 max-bf16); fi
    for arm in "${engines[@]}"; do
        date -u
        sysctl vm.swapusage
        bash experiments/conversation.sh "$d" "$arm" 1 64
    done
done
