#!/bin/bash
# Diagnostic runs use the same accepted and rejected proposal positions.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?expected a new directory}
metal=$(cd "${2:?Mojo Metal directory}" && pwd)
server=$(cd "${3:?snapshot server directory}" && pwd)
port=18986
url=http://127.0.0.1:$port
mkdir "$out"
out=$(cd "$out" && pwd)
pid=
stop() {
    if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; pid=; fi
}
trap stop EXIT
trap 'exit 130' INT TERM
unset LAB_VARIANT LAB_MOJO_DRAFT LAB_PIPE LAB_MTP_EXT LAB_BOUNDED DYLD_LIBRARY_PATH
jq '{model:"qwen4b", prompt:.sample.dinner.prompt, temperature:0, cache_prompt:false, max_tokens:12}' results/pipeline/inputs.json >"$out/input.json"
arms=(control mojo)
if [[ ${4:-} == traffic ]]; then arms=(control fresh short); fi
if [[ ${4:-} == traffic && -n ${KV_DIR:-} ]]; then arms+=(kv); fi
if [[ ${4:-} == q6 ]]; then arms=(control q6); fi
width=1
if [[ ${4:-} == four ]]; then
    arms=(control four)
    width=3
    export LAB_V4_DUMP=1
    jq '.max_tokens=96' "$out/input.json" > "$out/quad.json"
fi
for arm in "${arms[@]}"; do
    if curl -s --max-time 2 "$url/health" >/dev/null; then echo 'port in use' >&2; exit 1; fi
    mkdir "$out/$arm"
    libs=$server
    options=()
    unset LLAMA_MTP_DRAFT_VOCAB LLAMA_MTP_DRAFT_FALLBACK
    if [[ $arm == fresh || $arm == short || $arm == kv ]]; then options=(--ctx-checkpoints 0); fi
    if [[ $arm == short || $arm == kv ]]; then
        libs="$metal:$server"
        if [[ $arm == kv ]]; then libs="$KV_DIR:$server"; fi
        export LLAMA_MTP_DRAFT_VOCAB=65536
    fi
    if [[ $arm == mojo ]]; then libs="$metal:$server"; fi
    if [[ $width == 3 ]]; then
        unset LAB_V4_HEAD LAB_V4_FFN
        libs="${KV_DIR:?set KV_DIR}:$server"
        options=(--ctx-checkpoints 0)
        export LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MTP_DRAFT_FALLBACK=1
        if [[ $arm == four ]]; then
            libs="$metal:$libs"
            export LAB_V4_TRACE=2
            if [[ -n ${FOUR_HEAD:-} ]]; then export LAB_V4_HEAD="$FOUR_HEAD"; fi
            if [[ -n ${FOUR_FFN:-} ]]; then export LAB_V4_FFN="$FOUR_FFN"; fi
        fi
    fi
    if [[ ${4:-} == q6 ]]; then
        unset LAB_Q6 LAB_Q6_FIRST LAB_Q6_TRACE
        libs="${KV_DIR:?set KV_DIR to the Mojo compact MTP library}:$server"
        options=(--ctx-checkpoints 0)
        export LLAMA_MTP_DRAFT_VOCAB=65536
        if [[ $arm == q6 ]]; then
            libs="$metal:$libs"
            export LAB_Q6=four LAB_Q6_TRACE=1
        fi
    fi
    env DYLD_LIBRARY_PATH="$libs" LAB_VERIFY_DUMP="$out/$arm" LAB_AIR_TRACE=1 \
        .cache/native/build/bin/llama-server -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf --alias qwen4b \
        -dev MTL0 -ngl 999 -t 4 -tb 4 -c 4096 -np 1 -fa on --no-cache-prompt --no-warmup --offline --no-ui \
        --reasoning off --host 127.0.0.1 --port "$port" --spec-type draft-mtp --spec-draft-n-max "$width" \
        --spec-draft-model .cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf ${options[@]+"${options[@]}"} >"$out/$arm/log" 2>&1 &
    pid=$!
    for n in {1..240}; do
        if curl -fs --max-time 2 "$url/health" >/dev/null; then break; fi
        if ! kill -0 "$pid" 2>/dev/null || [[ $n == 240 ]]; then tail -12 "$out/$arm/log"; exit 1; fi
        sleep .25
    done
    body=input
    if [[ $width == 3 ]]; then body=quad; fi
    curl -fsS --max-time 90 "$url/v1/completions" -H 'Content-Type: application/json' \
        --data-binary "@$out/$body.json" > "$out/$arm/response.json"
    stop
    grep 'LAB_SNAPSHOT' "$out/$arm/log"
    if [[ $width == 3 ]]; then
        for i in 0 1 2 3; do test -s "$out/$arm/kept-$i.state"; done
    else
        test -s "$out/$arm/accepted.state" && test -s "$out/$arm/rejected.state" || exit 1
    fi
done
