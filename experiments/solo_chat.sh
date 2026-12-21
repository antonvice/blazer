#!/bin/bash
# Three matched orders per task. Keep all models resident and one active request.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?fresh chat folder}
lib=$(cd "${2:?solo library}" && pwd)
slot=$(jq -er .winner "${3:?screening result}")
mkdir "$d"
src=.cache/solo/render/prompts.json
export LAB_WARM_INPUT="$d/warm.json" LAB_PROMPT_IDS=1
jq '.long' results/sustained/inputs.json > "$LAB_WARM_INPUT"
unset DYLD_LIBRARY_PATH LAB_SOLO LAB_AIR_TRACE LAB_SMART
pids=()
stop(){
    for pid in "${pids[@]+"${pids[@]}"}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop EXIT
trap 'exit 130' INT TERM
port=18982
for arm in stock-q4 native-q4 mojo-q4; do
    bin=.cache/native/build/bin
    overlay=
    if [[ $arm == stock-q4 ]]; then bin=.cache/stock-bin; fi
    if [[ $arm == mojo-q4 ]]; then overlay=$lib; export LAB_SOLO=$slot; fi
    url=http://127.0.0.1:$port/health
    if curl -s --max-time 1 "$url" >/dev/null; then exit 1; fi
    DYLD_LIBRARY_PATH="$overlay" "$bin/llama-server" --host 127.0.0.1 --port "$port" \
      -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf --alias qwen4b -dev MTL0 -ngl 999 \
      -t 4 -tb 4 -c 4096 -np 1 -fa on -ub 1024 --no-cache-prompt --no-warmup --offline --no-ui \
      --reasoning off --ctx-checkpoints 0 > "$d/$arm.log" 2>&1 &
    pid=$!
    pids+=("$pid")
    for n in {1..240}; do
        if curl -fs --max-time 2 "$url" >/dev/null; then break; fi
        if ! kill -0 "$pid" || [[ $n == 240 ]]; then tail "$d/$arm.log"; exit 1; fi
        sleep .25
    done
    port=$((port+1))
done
date -u
sysctl vm.swapusage
LAB_WARM="$d/warming.json" node experiments/conversation.mjs crossover "$src" 3 18982 64 stock-q4,native-q4,mojo-q4 solo |
    tee "$d/requests.jsonl" | jq -c --unbuffered '[.round,.task,.arm,.output_tokens,.ms,.decode_tps]'
date -u
sysctl vm.swapusage
jq -es --argjson tasks "$(jq -c keys "$src")" -f experiments/conversation.jq "$d/requests.jsonl" > "$d/checks.json"
[[ $(grep 'LAB_AIR dispatch' "$d/mojo-q4.log" | awk '{print $3}' |sort -u |wc -l) -eq 32 ]]
! grep -q 'LAB_AIR unavailable' "$d/mojo-q4.log"
