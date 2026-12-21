#!/bin/bash
# Reverse the starting engine on every chat from the preceding BF16 block.
# Q5_K kernels are intentionally absent. This checks repeatability against MAX.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?new BF16 directory}
out=${2:?result directory}
mkdir "$d"
src=.cache/solo/render/prompts.json
node experiments/polyglot_ids.mjs "$src"
export LAB_PROMPT_IDS=1 LAB_WARM_INPUT="$d/warm.json" LLAMA_ARG_CTX_CHECKPOINTS=0
unset LAB_SOLO LAB_STEP_TRACE DYLD_LIBRARY_PATH
jq '.long' results/sustained/inputs.json > "$LAB_WARM_INPUT"
for block in 0 1; do
    b="$d/$block"
    mkdir "$b"
    export PROMPTS="$b/prompts.json"
    jq --argjson i "$block" 'to_entries|.[$i*8:($i+1)*8]|from_entries' "$src" > "$PROMPTS"
    engines=(native-bf16 max-bf16)
    if [[ $block == 1 ]]; then engines=(max-bf16 native-bf16); fi
    for arm in "${engines[@]}"; do
        date -u
        sysctl vm.swapusage
        bash experiments/conversation.sh "$b" "$arm" 1 64
    done
done
node experiments/solo_stats.mjs bf "$d" "$out"
node experiments/step_bf.mjs "$out"
