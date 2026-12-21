#!/bin/bash
# Held-out histories. Exercise the user-facing command and swap order on each repeat.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?new folder}
out=${2:?results}
mkdir "$d"
unset LAB_STEP_TRACE LAB_SOLO LAB_SMART DYLD_LIBRARY_PATH
node experiments/step_inputs.mjs
export LAB_WARM_INPUT="$d/warm.json" LAB_PROMPT_IDS=1
jq '.long' results/sustained/inputs.json > "$LAB_WARM_INPUT"
pids=()
stop(){
    for pid in "${pids[@]+"${pids[@]}"}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop EXIT
trap 'exit 130' INT TERM
for p in 18982 18983; do
    url=http://127.0.0.1:$p/health
    if curl -s --max-time 1 "$url" >/dev/null; then exit 1; fi
    if [[ $p == 18982 ]]; then
        .cache/stock-bin/llama-server --host 127.0.0.1 --port "$p" \
          -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf --alias qwen4b -dev MTL0 -ngl 999 \
          -t 4 -tb 4 -c 4096 -np 1 -fa on --temp 0 --no-cache-prompt --no-warmup --offline --no-ui \
          --reasoning off --ctx-checkpoints 0 >"$d/$p.log" 2>&1 &
    else
        ./qwen serve --fresh --mojo-qkv --port "$p" >"$d/$p.log" 2>&1 &
    fi
    pid=$!
    pids+=("$pid")
    for n in {1..240}; do
        if curl -fs --max-time 2 "$url" >/dev/null; then break; fi
        if ! kill -0 "$pid" || [[ $n == 240 ]]; then tail "$d/$p.log"; exit 1; fi
        sleep .25
    done
    lsof -nP -p "$pid" -Fn | grep '/libggml-metal' > "$d/$p.loaded"
done
grep -F '.cache/step/metal/libggml-metal' "$d/18983.loaded"
# dyld can resolve the server's original build rpath. Check the actual bytes.
cmp .cache/stock-bin/libggml-metal.dylib "$(sed 's/^n//' "$d/18982.loaded")"
node experiments/conversation.mjs render "$d/prompts.json" 0 18982 128 .cache/step/fresh.json
date -u
LAB_WARM="$d/warming.json" node experiments/conversation.mjs crossover "$d/prompts.json" 2 18982 128 stock-q4,mojo-q4 longer |
    tee "$d/requests.jsonl" | jq -c --unbuffered '[.round,.task,.arm,.output_tokens,.ms,.decode_tps]'
date -u
jq -es --argjson tasks "$(jq -c keys "$d/prompts.json")" -f experiments/conversation.jq "$d/requests.jsonl" > "$d/checks.json"
if grep -qE 'LAB_AIR unavailable|STEP_HIT' "$d/18983.log"; then exit 1; fi
node experiments/step_fresh.mjs "$d" "$out"
