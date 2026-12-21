#!/bin/bash
# One Mac GPU, one loaded server at a time. Every arm sees every order position.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?usage: bash experiments/real_prompts.sh NEW_DIRECTORY [--lookup]}
if [[ -n "${2:-}" && "$2" != --lookup ]]; then exit 2; fi
mkdir "$out"
work=$(mktemp -d /tmp/qwen-bench.XXXXXXXX)
pid=
stop_server() {
    if [[ -n "$pid" ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" || true
        pid=
    fi
}
trap 'stop_server; rm -f "$work"/*.sock "$work"/server.log; rmdir "$work"' EXIT
trap 'exit 130' INT TERM
model=.cache/models/Qwen3.5-4B-Q4_K_M.gguf
stock=.cache/stock-bin
before=.cache/build/bin
native=.cache/native/build/bin
unset LAB_VARIANT LAB_MOJO_DRAFT LAB_BOUNDED DYLD_LIBRARY_PATH
shasum -a 256 "$model" experiments/real_prompts.json engine/draft.mojo \
    "$stock"/{llama-server,libllama*.dylib,libggml-metal.dylib} \
    "$before"/{llama-server,libllama*.dylib,libggml-metal.dylib} \
    "$native"/{llama-server,libllama*.dylib,libggml-metal.dylib} > "$out/sha256.txt"
date -u > "$out/host.txt"
sysctl hw.memsize machdep.cpu.brand_string >> "$out/host.txt"
"$native/llama-server" --list-devices >> "$out/host.txt" 2>&1
args=(-m "$model" -dev MTL0 -ngl 999 -t 4 -tb 4 -c 4096 -np 1 -fa on
      --no-cache-prompt --reasoning off --no-warmup --offline --no-ui --temp 0)
lookup=(--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16)
orders=('stock before mojo lookup' 'before lookup stock mojo' 'lookup mojo before stock' 'mojo stock lookup before')
tasks=(edit extract config explain)
if [[ ${2:-} == --lookup ]]; then
    # Previous opt-in settings, same-binary stock algorithm, and Mojo.
    orders=('previous matched mojo' 'matched mojo previous' 'mojo previous matched')
    tasks=(edit extract config)
fi
for round in "${!orders[@]}"; do
    for arm in ${orders[round]}; do
        unset LAB_MOJO_DRAFT
        extra=()
        case "$arm" in
            stock) bin=$stock ;;
            before) bin=$before ;;
            lookup) bin=$stock; extra=("${lookup[@]}") ;;
            previous) bin=$before; extra=(--spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 8) ;;
            matched) bin=$native; extra=("${lookup[@]}") ;;
            mojo) bin=$native; extra=("${lookup[@]}"); export LAB_MOJO_DRAFT=1 ;;
        esac
        sock="$work/$round-$arm.sock"
        "$bin/llama-server" "${args[@]}" ${extra[@]+"${extra[@]}"} --host "$sock" > "$work/server.log" 2>&1 &
        pid=$!
        for attempt in {1..600}; do
            if curl -fs --unix-socket "$sock" http://localhost/health >/dev/null; then break; fi
            if ! kill -0 "$pid" 2>/dev/null || [[ $attempt == 600 ]]; then
                tail -30 "$work/server.log" >&2
                exit 1
            fi
            sleep 0.1
        done
        curl -fsS --unix-socket "$sock" http://localhost/completion --max-time 120 \
            -H 'Content-Type: application/json' \
            -d '{"prompt":"The capital of France is","n_predict":8,"temperature":0,"cache_prompt":false}' >/dev/null
        for index in "${!tasks[@]}"; do
            task=${tasks[(round + index) % ${#tasks[@]}]}
            bash experiments/real_request.sh "$sock" "$task" |
                jq -c --arg arm "$arm" --argjson round "$((round + 1))" \
                '. + {arm:$arm, round:$round}' >> "$out/requests.jsonl"
            tail -1 "$out/requests.jsonl" | jq -c '[.round,.arm,.task,.seconds,.timings.predicted_n,
                .timings.draft_n_accepted,.timings.draft_n,.stop_type]'
        done
        stop_server
    done
done
jq -es -f experiments/real_prompts.jq "$out/requests.jsonl" > "$out/summary.json"
