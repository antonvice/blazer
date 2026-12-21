#!/bin/bash
# Separate resident servers for BF16. Only one model is loaded at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?new benchmark directory}
src=results/verify30/prompts.json
shasum -a 256 -c results/verify30/frozen.sha256
export KV_DIR="$PWD/.cache/traffic/kv" LLAMA_ARG_CTX_CHECKPOINTS=0 LLAMA_MTP_DRAFT_FALLBACK=1
mkdir -p "$b"
export LAB_WARM_INPUT="$b/warm.json"
jq '.long' results/sustained/inputs.json >"$LAB_WARM_INPUT"
if [[ ! -s $b/render/prompts.json ]]; then
    PROMPTS="$src" LAB_RENDER_ONLY=1 bash experiments/conversation.sh "$b/render" stock-q4 1 128
fi
jq -e '[.[]|.tokens|length] | [length,min,max] | select(.[0]==30 and .[1]>=512 and .[2]+128<=4096)' "$b/render/prompts.json"
for half in 0 1; do
    d="$b/bf$half"
    mkdir -p "$d"
    export PROMPTS="$d/prompts.json"
    jq --argjson i "$half" 'to_entries|.[$i*15:($i+1)*15]|from_entries' "$b/render/prompts.json" > "$PROMPTS"
    arms=(max-bf16 mtp3-compact-bf16)
    if [[ $half == 1 ]]; then arms=(mtp3-compact-bf16 max-bf16); fi
    for arm in "${arms[@]}"; do
        if [[ ! -s "$d/$arm.jsonl" ]]; then
            echo "Starting $arm half $half"
            sysctl vm.swapusage
            bash experiments/conversation.sh "$d" "$arm" 1 128 >"$d/$arm.client" 2>&1 || { tail -8 "$d/$arm.client"; exit 1; }
        fi
    done
done
