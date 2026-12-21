#!/bin/bash
# Keep the same three servers warm. Run only one request at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?usage: paired_draft.sh NEW_DIRECTORY}
mkdir "$out"
tmp=$(mktemp -d /tmp/draft.XXXXXXXX)
pids=()
stop() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
    rm -f "$tmp"/*.sock
    rmdir "$tmp"
}
trap stop EXIT
trap 'exit 130' INT TERM
bin=.cache/native/build/bin
model=.cache/models/Qwen3.5-4B-Q4_K_M.gguf
unset LAB_VARIANT LAB_MOJO_DRAFT LAB_BOUNDED DYLD_LIBRARY_PATH
shasum -a 256 "$model" "$bin"/{llama-server,libllama-common.dylib,libllama-server-impl.dylib,libggml-metal.dylib} \
    engine/{draft.mojo,bounded_draft.mojo,bounded.patch} experiments/{held_out.json,real_prompts.json} > "$out/sha256.txt"
jq -s 'add' experiments/{real_prompts,held_out}.json > "$out/prompts.json"
for arm in matched mojo bounded; do
    flags=()
    case "$arm" in
        mojo) flags=(LAB_MOJO_DRAFT=1);;
        bounded) flags=(LAB_BOUNDED=1);;
    esac
    sock="$tmp/$arm.sock"
    env ${flags[@]+"${flags[@]}"} "$bin/llama-server" --host "$sock" -m "$model" \
        -dev MTL0 -ngl 999 -t 4 -tb 4 -c 4096 -np 1 -fa on --no-cache-prompt \
        --reasoning off --no-warmup --offline --no-ui --temp 0 --spec-type ngram-simple \
        --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16 > "$out/$arm.log" 2>&1 &
    pids+=($!)
    for i in {1..600}; do
        if curl -fs --unix-socket "$sock" http://localhost/health >/dev/null; then break; fi
        if ! kill -0 "$!" || [[ $i == 600 ]]; then tail "$out/$arm.log"; exit 1; fi
        sleep .1
    done
    bash experiments/real_request.sh "$sock" edit > "$out/warm-$arm.json"
done
orders=('matched mojo bounded' 'bounded mojo matched' 'mojo bounded matched'
        'matched bounded mojo' 'bounded matched mojo' 'mojo matched bounded')
tasks=(config extract backup note)
for r in "${!orders[@]}"; do
    for i in "${!tasks[@]}"; do
        task=${tasks[(r+i)%4]}
        for arm in ${orders[r]}; do
            bash experiments/real_request.sh "$tmp/$arm.sock" "$task" "$out/prompts.json" |
                jq -c --arg arm "$arm" --argjson round "$((r+1))" '.+{arm:$arm, round:$round}' >> "$out/requests.jsonl"
            tail -1 "$out/requests.jsonl" | jq -c '[.round,.task,.arm,.seconds,.timings.prompt_ms,.timings.predicted_ms,.timings.draft_n_accepted,.timings.draft_n]'
        done
    done
done
jq -es -f experiments/paired_draft.jq "$out/requests.jsonl" > "$out/summary.json"
