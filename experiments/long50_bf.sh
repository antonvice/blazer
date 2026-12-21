#!/bin/bash
# Separate BF16 comparison on the entire everyday chat category.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?new directory relative to the workspace}
o=${2:?results with validated input IDs}
smart=${3:-.cache/polyglot/spread}
mkdir "$b"
shasum -a 256 -c results/long50/frozen.sha256
export LAB_PROMPT_IDS=1 LAB_WARM_INPUT="$b/warm.json" LLAMA_ARG_CTX_CHECKPOINTS=0
export SMART_DIR="$PWD/$smart" KV_DIR="$PWD/.cache/traffic/kv"
unset LAB_KEEP_MTP LAB_SINGLE_TURN SMART_BATCH
jq '.long' results/sustained/inputs.json > "$LAB_WARM_INPUT"
jq -e 'with_entries(select(.key|endswith("_chat")))|select(length==10)' "$o/inputs.json" > "$b/chats.json"
node experiments/polyglot_ids.mjs "$b/chats.json"
for block in 0 1; do
    d="$b/$block"
    mkdir "$d"
    export PROMPTS="$d/prompts.json"
    jq --argjson i "$block" 'to_entries|.[$i*5:($i+1)*5]|from_entries' "$b/chats.json" > "$PROMPTS"
    engines=(max-bf16 mtp3-smart-bf16)
    if [[ $block == 1 ]]; then engines=(mtp3-smart-bf16 max-bf16); fi
    for arm in "${engines[@]}"; do
        date -u
        sysctl vm.swapusage
        # conversation.sh accepts the generic smart arm label. SMART_DIR
        # selects the interleaved binary. Verify the actual probe positions.
        bash experiments/conversation.sh "$d" "$arm" 1 128
    done
done
node experiments/long50_bf.mjs "$b" "$o"
