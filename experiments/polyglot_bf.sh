#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?benchmark directory}
phase=${2:?max0, smart0, smart1 or max1}
export LAB_WARM_INPUT="$b/warm.json" LAB_PROMPT_IDS=1 LLAMA_ARG_CTX_CHECKPOINTS=0
export SMART_DIR="$PWD/$b/smart" KV_DIR="$PWD/.cache/traffic/kv"
src=results/polyglot/prompts.json
shasum -a 256 -c results/polyglot/frozen.sha256
if [[ $phase == max0 && ! -s "$b/render/prompts.json" ]]; then
    mkdir -p "$b"
    jq '.long' results/sustained/inputs.json >"$LAB_WARM_INPUT"
    PROMPTS="$src" LAB_RENDER_ONLY=1 bash experiments/conversation.sh "$b/render" stock-q4 1 80
fi
case $phase in
    max[01]) arm=max-bf16 ;;
    smart[01]) arm=mtp3-smart-bf16 ;;
    *) exit 2 ;;
esac
half=${phase: -1}
d="$b/bf$half"
mkdir -p "$d"
export PROMPTS="$d/prompts.json"
jq --argjson i "$half" 'to_entries|.[$i*16:($i+1)*16]|from_entries|select(length==16)' "$b/render/prompts.json" > "$PROMPTS"
sysctl vm.swapusage
bash experiments/conversation.sh "$d" "$arm" 1 80
sysctl vm.swapusage
