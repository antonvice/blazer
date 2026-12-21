#!/bin/bash
# Warm each server, then measure serialized, prefix-cache-free requests.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?expected output directory}
arm=${2:?expected stock-q4, native-q4, paired-q4, mtp1-q4, stock-bf16, native-bf16, or max-bf16}
rounds=${3:-3}
limit=${4:-64}
port=${BENCH_PORT:-18978}
[[ $rounds =~ ^[1-9][0-9]*$ && $limit =~ ^[1-9][0-9]*$ && $limit -ge 2 ]] || exit 2
mkdir -p "$out"
[[ ! -e "$out/$arm.jsonl" ]] || { echo "$arm already recorded in $out" >&2; exit 1; }
unset LAB_VARIANT LAB_BOUNDED LAB_MOJO_DRAFT DYLD_LIBRARY_PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MAX_DISABLE_TELEMETRY=1
base="$PWD/.cache/models/Qwen3.5-4B"
pids=()
stop() {
    for pid in "${pids[@]+"${pids[@]}"}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop EXIT
trap 'exit 130' INT TERM
start() {
    local name=$1 target=$2 bin=.cache/native/build/bin model pid attempt
    local extra=()
    if curl -s --max-time 2 "http://127.0.0.1:$target/v1/models" >/dev/null; then echo "port busy" >&2; exit 1; fi
    case $name in
        *-q4) model=$base-Q4_K_M.gguf ;;
        *-bf16) model=$base-BF16.gguf ;;
        *) exit 2 ;;
    esac
    case $name in
        stock-q4|stock-bf16) bin=.cache/stock-bin ;;
        native-q4|native-bf16|max-bf16) ;;
        mtp3-smart-q4|mtp3-smart-bf16)
            export DYLD_LIBRARY_PATH="${SMART_DIR:?smart server}:${KV_DIR:?compact library}"
            export LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MTP_DRAFT_FALLBACK=1 LAB_SMART=1 LAB_SMART_TRACE=1 LAB_EARLY=1
            extra=(--ctx-checkpoints 0 -ub "${SMART_BATCH:-1024}" --spec-type draft-mtp --spec-draft-n-max 3
                   --spec-draft-model "$base-MTP-Q4_K_M.gguf") ;;
        mtp[123]-compact-bf16|mtp3-adaptive-bf16)
            export DYLD_LIBRARY_PATH="${KV_DIR:?set KV_DIR}" LLAMA_MTP_DRAFT_VOCAB=65536
            if [[ $name == mtp3-adaptive-bf16 ]]; then
                export DYLD_LIBRARY_PATH="${POLICY_DIR:?set POLICY_DIR}:$KV_DIR" LAB_ADAPTIVE=1 LAB_POLICY_TRACE=1
            fi
            extra=(--spec-type draft-mtp --spec-draft-n-max "${name:3:1}"
                   --spec-draft-model "$base-MTP-Q4_K_M.gguf") ;;
        max-serial-bf16) extra=(--no-enable-overlap-scheduler) ;;
        mtp[1-4]-q4|mtp[1-4]-small-q4|mtp[1-4]-bf16)
            extra=(--spec-type draft-mtp --spec-draft-n-max "${name:3:1}")
            if [[ $name == *-small-q4 ]]; then
                extra+=(--spec-draft-model "$base-MTP-Q4_K_M.gguf")
            elif [[ $name == *-q4 ]]; then
                extra+=(--spec-draft-model "$base-MTP-BF16.gguf")
            fi ;;
        *) exit 2 ;;
    esac
    if [[ $name == max-* ]]; then
        [[ -s "$out/prompts.json" ]] || { echo "Render prompts with stock first" >&2; exit 1; }
        .cache/max/bin/max serve --model "$PWD/.cache/models/max-Qwen3.5-4B" --devices gpu:0 \
            --host 127.0.0.1 --port "$target" --served-model-name qwen4b --max-length 4096 \
            --max-batch-size 1 --no-enable-prefix-caching ${extra[@]+"${extra[@]}"} > "$out/$name.log" 2>&1 &
    else
        "$bin/llama-server" --host 127.0.0.1 --port "$target" -m "$model" --alias qwen4b \
            -dev MTL0 -ngl 999 -t 4 -tb 4 -c 4096 -np 1 -fa on --no-cache-prompt \
            --no-warmup --offline --no-ui --reasoning off ${extra[@]+"${extra[@]}"} > "$out/$name.log" 2>&1 &
    fi
    pid=$!
    pids+=("$pid")
    for attempt in {1..1800}; do
        if curl --max-time 2 -fs "http://127.0.0.1:$target/v1/models" | jq -e 'any(.data[]; .id=="qwen4b")' >/dev/null; then return; fi
        if ! kill -0 "$pid" 2>/dev/null || [[ $attempt == 1800 ]]; then tail -15 "$out/$name.log" >&2; exit 1; fi
        sleep .5
    done
}
count=$(jq -e 'length | select(. > 0)' "${PROMPTS:-experiments/conversation.json}")
if [[ $arm == paired-q4 ]]; then
    start stock-q4 "$port"
    start native-q4 "$((port+1))"
    count=$((count*2))
else
    start "$arm" "$port"
fi
if [[ ! -s "$out/prompts.json" ]]; then
    node experiments/conversation.mjs render "$out/prompts.json" 0 "$port" "$limit" "${PROMPTS:-experiments/conversation.json}"
fi
if [[ ${LAB_RENDER_ONLY:-} == 1 ]]; then exit 0; fi
node experiments/conversation.mjs "$arm" "$out/prompts.json" "$rounds" "$port" "$limit" | tee "$out/$arm.partial" |
    jq --unbuffered -c '[.round,.task,.arm,.prompt_length_match,.output_tokens,.ttft_ms,.decode_tps,.timings.draft_n_accepted,.timings.draft_n]'
jq -es --argjson n "$((count*rounds))" 'length==$n and all(.prompt_length_match and (.prompt_ids_match != false))' "$out/$arm.partial" >/dev/null
jq -es --argjson tasks "$(jq -c keys "$out/prompts.json")" -f experiments/conversation.jq "$out/$arm.partial" >/dev/null
mv "$out/$arm.partial" "$out/$arm.jsonl"
