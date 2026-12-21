#!/bin/bash
# Crossover check for the only variant that improved median TTFT in both launch orders.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?handoff directory}
o=${2:?results directory}
dir="$b/confirm"
mkdir "$dir"
export LAB_PROMPT_IDS=1 LAB_WARM_INPUT="$b/warm.json" LAB_SMART=1 LAB_EARLY=1 LAB_SMART_TRACE=1
export LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MTP_DRAFT_FALLBACK=1
unset LAB_DIRECT LAB_TRIM_PENDING LAB_HANDOFF_TRACE LAB_SINGLE_TURN LAB_KEEP_MTP
jq -e '.inputs|select(length==12)' results/polyglot/followup.json > "$dir/inputs.json"
base="$PWD/.cache/models/Qwen3.5-4B"
overlay="$PWD/${3:-.cache/polyglot/spread}:$PWD/$b/model"
pids=()
stop(){
    for p in "${pids[@]+"${pids[@]}"}"; do kill -TERM "$p" 2>/dev/null || true; done
    wait || true
}
trap stop EXIT
trap 'exit 130' INT TERM
for arm in baseline both; do
    port=18982
    if [[ $arm == both ]]; then port=18983; export LAB_DIRECT=1 LAB_TRIM_PENDING=1; fi
    url="http://127.0.0.1:$port/health"
    if curl -s --max-time 1 "$url" >/dev/null; then exit 1; fi
    DYLD_LIBRARY_PATH="$overlay" .cache/native/build/bin/llama-server --host 127.0.0.1 --port "$port" \
      -m "$base-Q4_K_M.gguf" --alias qwen4b -dev MTL0 -ngl 999 -t 4 -tb 4 -c 4096 -np 1 -fa on \
      --no-cache-prompt --no-warmup --offline --no-ui --reasoning off --ctx-checkpoints 0 -ub 1024 \
      --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-model "$base-MTP-Q4_K_M.gguf" >"$dir/$arm.log" 2>&1 &
    pid=$!
    pids+=("$pid")
    for n in {1..240}; do
        if curl -fs --max-time 2 "$url" >/dev/null; then break; fi
        if ! kill -0 "$pid" 2>/dev/null || [[ $n == 240 ]]; then tail "$dir/$arm.log"; exit 1; fi
        sleep .25
    done
done
node experiments/conversation.mjs crossover "$dir/inputs.json" 2 18982 24 baseline,both confirm |
    tee "$dir/requests.jsonl" | jq -c --unbuffered '[.task,.arm,.ttft_ms,.ms]'
node experiments/handoff_stats.mjs "$b" "$o" confirm
