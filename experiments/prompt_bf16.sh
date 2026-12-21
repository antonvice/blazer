#!/bin/bash
# A second set of conversations. Keep just one BF16 target resident.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?working directory}
export LLAMA_ARG_CTX_CHECKPOINTS=0 PROMPTS=experiments/m4_holdout.json
export KV_DIR="${KV_DIR:-$PWD/.cache/traffic/kv}"
unset LAB_WARM LLAMA_MTP_DRAFT_VOCAB LAB_EARLY LAB_DELTA LAB_ACT LAB_EXPAND
for block in forward reverse; do
    arms=(stock-bf16 max-bf16 native-bf16 mtp3-compact-bf16)
    if [[ $block == reverse ]]; then arms=(mtp3-compact-bf16 native-bf16 max-bf16 stock-bf16); fi
    for arm in "${arms[@]}"; do
        if [[ ! -s "$b/$block/$arm.jsonl" ]]; then
            bash experiments/conversation.sh "$b/$block" "$arm" 1 24
        fi
    done
done
