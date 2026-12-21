#!/bin/bash
# Test the same public entry points documented for local users.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?new output directory}
mkdir "$out"
unset DYLD_LIBRARY_PATH LAB_MOJO_DRAFT LAB_BOUNDED LAB_VARIANT LAB_PIPE
export LAB_AIR_TRACE=1
head_file=.cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf
reject() {
    if ./qwen run hi --mojo-ffn "$@" >"$out/reject.log" 2>&1; then exit 1; fi
    grep -q 'requires the default 4B' "$out/reject.log"
}
reject --device cpu
reject --draft
reject --mtp-tokens 2
reject --model other.gguf
./qwen run "Explain why clouds float in one sentence." --mojo-ffn --tokens 12 >"$out/run.txt" 2>"$out/run.log"
grep -q 'LAB_AIR dispatch' "$out/run.log"
port=18987
url=http://127.0.0.1:$port
pid=
stop() {
    if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; pid=; fi
}
trap stop EXIT
trap 'exit 130' INT TERM
jq '{model:"qwen4b", messages:.followup, chat_template_kwargs:{enable_thinking:false}, temperature:0, cache_prompt:false, max_tokens:24}' experiments/conversation.json >"$out/request.json"
for arm in default single pair; do
    if curl -s --max-time 2 "$url/health" >/dev/null; then echo 'port in use' >&2; exit 1; fi
    options=()
    if [[ $arm != default ]]; then options=(--mojo-ffn); fi
    if [[ $arm == pair ]]; then options+=(--mtp-model "$head_file"); fi
    ./qwen serve --port "$port" ${options[@]+"${options[@]}"} >"$out/$arm.log" 2>&1 &
    pid=$!
    for n in {1..240}; do
        if curl -fs --max-time 2 "$url/health" >/dev/null; then break; fi
        if ! kill -0 "$pid" 2>/dev/null || [[ $n == 240 ]]; then tail -12 "$out/$arm.log"; exit 1; fi
        sleep .25
    done
    curl -fsS --max-time 90 "$url/v1/chat/completions" -H 'Content-Type: application/json' \
        --data-binary "@$out/request.json" > "$out/$arm.json"
    stop
    jq -e --arg arm "$arm" --slurpfile ref results/pipeline/requests.jsonl '
        .choices[0].finish_reason=="length" and .usage.completion_tokens==24 and .timings.cache_n==0 and
        (.choices[0].message.content==([$ref[] | select(.task=="followup" and .arm=="stock-q4" and .test=="sample")][0].text)) and
        (if $arm=="pair" then .timings.draft_n>0 else (.timings.draft_n//0)==0 end)' "$out/$arm.json"
    if [[ $arm == default ]]; then
        if grep -q LAB_AIR "$out/$arm.log"; then exit 1; fi
    else
        [[ $(grep -Eo 'LAB_AIR dispatch .* ffn_swiglu-([0-9]|[12][0-9]|3[01])$' "$out/$arm.log" | sort -u | wc -l) -eq 32 ]]
    fi
done
