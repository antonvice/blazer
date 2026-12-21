#!/bin/bash
# Multiple resident models, one active request. Never replace installed libraries.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?expected new directory}
probe=${2:?expected probe build}
mode=${3:?expected benchmark mode, e.g. verify4 for calibration or verify30 for the four-way test}
rounds=${4:-3}
cap=${5:-32}
port=${BENCH_PORT:-18982}
case "$mode" in
    profile) arms=(native-q4 mtp1-small-q4 mtp1-ext-q4) ;;
    groups) arms=(native-q4 groups4-q4 groups8-q4) ;;
    join) arms=(stock-q4 native-q4 joined-q4) ;;
    sample) arms=(stock-q4 native-q4 gpu-q4) ;;
    pipe) arms=(stock-q4 gpu-q4 async-q4) ;;
    validate) arms=(stock-q4 native-q4 async-q4) ;;
    speculate) arms=(stock-q4 mtp1-small-q4 mtp1-gpu-q4) ;;
    inline) arms=(stock-q4 mtp1-small-q4 mtp1-mojo-q4) ;;
    single) arms=(stock-q4 native-q4 mojo-q4) ;;
    prefill) arms=(stock-q4 mtp1-small-q4 stock-fresh-q4 mtp1-fresh-q4) ;;
    traffic) arms=(stock-fresh-q4 mtp1-small-q4 mtp1-fresh-q4 mtp1-short-q4) ;;
    catchup) arms=(stock-fresh-q4 mtp1-fresh-q4 mtp1-short-q4 mtp1-kv-q4) ;;
    public|public3)
        depth=1
        if [[ $mode == public3 ]]; then depth=3; fi
        arms=(stock-fresh-q4 "mtp$depth-kv-q4") ;;
    depth) arms=(stock-fresh-q4 mtp1-kv-q4 mtp2-kv-q4 mtp3-kv-q4) ;;
    adaptive) arms=(stock-fresh-q4 mtp3-kv-q4 mtp3-adaptive-q4) ;;
    sustained)
        [[ $rounds == 3 && $cap == 512 ]] || exit 2
        arms=(stock-fresh-q4 mtp3-kv-q4 mtp3-cost-q4) ;;
    fused) arms=(mtp3-adaptive-q4 mtp3-early-q4 mtp3-fused-q4 mtp3-chunk-q4) ;;
    shared) arms=(mtp3-kv-q4 mtp3-fused-q4) ;;
    verify4) arms=(mtp3-kv-q4 mtp3-head4-q4 mtp3-ffn4-q4) ;;
    verify30) arms=(stock-fresh-q4 mtp3-kv-q4 mtp3-four-q4 mtp3-stock-q4) ;;
    polyglot) arms=(stock-fresh-q4 mtp3-kv-q4 mtp3-smart-q4 mtp3-stock-q4) ;;
    smartcheck) arms=(mtp3-kv-q4 mtp3-smart-q4 mtp3-keep-q4) ;;
    spread) arms=(stock-fresh-q4 mtp3-smart-q4 mtp3-spread-q4) ;;
    prompt) arms=(stock-fresh-q4 mtp3-kv-q4 mtp3-delta-q4 mtp3-expand-q4) ;;
    coverage) arms=(mtp3-kv-q4 mtp3-restricted-q4) ;;
    q6) arms=(stock-fresh-q4 mtp1-kv-q4 mtp1-q6-q4 mtp1-early-q4) ;;
    latency) arms=(mtp1-kv-q4 mtp1-gdn-q4 mtp1-batch-q4 mtp1-nofa-q4) ;;
    batch128) arms=(mtp1-kv-q4 mtp1-batch-q4) ;;
    confirm) arms=(stock-q4 "${6:-native-q4}") ;;
    *) exit 2 ;;
esac
mkdir "$out"
probe=$(cd "$probe"; pwd)
pids=()
stop() {
    for pid in "${pids[@]+"${pids[@]}"}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop EXIT
trap 'exit 130' INT TERM
unset LAB_VARIANT LAB_Q4_GROUPS LAB_MOJO_DRAFT LAB_BOUNDED DYLD_LIBRARY_PATH LAB_PIPE
for i in "${!arms[@]}"; do
    arm=${arms[i]}
    p=$((port+i))
    ! curl -s --max-time 2 "http://127.0.0.1:$p/health" >/dev/null || exit 2
    bin=.cache/native/build/bin
    options=()
    overlay=
    pipe=0
    groups=2
    if [[ $mode == profile ]]; then overlay=$probe/stages; fi
    case $arm in
        stock-q4|stock-fresh-q4) bin=.cache/stock-bin ;;
        native-q4) ;;
        mojo-q4) overlay=$probe ;;
        gpu-q4) overlay=$probe ;;
        async-q4) overlay=$probe; pipe=1; options=(-ot token_embd.weight=MTL0) ;;
        joined-q4) overlay=${JOIN_DIR:?set JOIN_DIR to the joined projection build} ;;
        groups[48]-q4) overlay=$probe/metal; groups=${arm:6:1} ;;
        mtp[123]-*-q4)
            options=(--spec-type draft-mtp --spec-draft-n-max "${arm:3:1}" --spec-draft-model "$PWD/.cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf")
            if [[ $arm == mtp1-ext-q4 ]]; then overlay=$probe; fi ;;
        *) exit 2 ;;
    esac
    unset LAB_MTP_EXT
    fa=on
    if [[ $mode == polyglot || $mode == smartcheck || $mode == spread ]]; then
        unset LAB_SMART LAB_EARLY LAB_SMART_TRACE LAB_KEEP_MTP LAB_STATIC_HEAD
        unset LLAMA_MTP_DRAFT_VOCAB LLAMA_MTP_DRAFT_FALLBACK
        options+=(--ctx-checkpoints 0)
        if [[ $arm == mtp3-stock-q4 ]]; then
            bin=.cache/stock-bin
        elif [[ $arm == mtp* ]]; then
            export LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MTP_DRAFT_FALLBACK=1
            if [[ $arm == mtp3-kv-q4 ]]; then
                overlay="${KV_DIR:?}:${STAGE_DIR:?}"
            else
                overlay="$probe:${KV_DIR:?}"
                if [[ $arm == mtp3-spread-q4 ]]; then overlay="${SPREAD_DIR:?}:$KV_DIR"; fi
                export LAB_SMART=1 LAB_SMART_TRACE=1 LAB_EARLY=1
                options+=(-ub "${SMART_BATCH:-1024}")
                if [[ $arm == mtp3-keep-q4 ]]; then export LAB_KEEP_MTP=1; fi
            fi
        fi
    fi
    if [[ $mode == verify4 || $mode == verify30 ]]; then
        unset LAB_V4_HEAD LAB_V4_FFN LAB_V4_TRACE LLAMA_MTP_DRAFT_VOCAB LLAMA_MTP_DRAFT_FALLBACK
        options+=(--ctx-checkpoints 0)
        if [[ $arm == mtp3-stock-q4 ]]; then
            bin=.cache/stock-bin
        elif [[ $arm == mtp* ]]; then
            overlay="${KV_DIR:?set KV_DIR}:${STAGE_DIR:?set STAGE_DIR}"
            export LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MTP_DRAFT_FALLBACK=1
            if [[ $arm != mtp3-kv-q4 ]]; then
                overlay="$probe:$overlay"
                export LAB_V4_TRACE=1
                if [[ $arm == mtp3-head4-q4 ]]; then export LAB_V4_HEAD="${FOUR_HEAD:?set FOUR_HEAD}"
                elif [[ $arm == mtp3-ffn4-q4 ]]; then export LAB_V4_FFN="${FOUR_FFN:?set FOUR_FFN}"
                elif [[ ${FOUR_CHOICE:?set FOUR_CHOICE} == ffn* ]]; then export LAB_V4_FFN="$FOUR_CHOICE"
                else export LAB_V4_HEAD="$FOUR_CHOICE"; fi
            fi
        fi
    fi
    if [[ $mode == shared ]]; then
        unset LAB_FUSED LAB_FIRST_CHUNK LAB_ACT LAB_EXPAND LAB_DELTA
        overlay="$probe:${KV_DIR:?set KV_DIR}"
        options+=(--ctx-checkpoints 0)
        export LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MTP_DRAFT_FALLBACK=1 LAB_PREFILL_TRACE=1
        if [[ $arm == mtp3-fused-q4 ]]; then export LAB_FUSED="${TILE:?set TILE}"; fi
    fi
    if [[ $mode == adaptive || $mode == fused || $mode == sustained ]]; then
        unset LAB_COST LAB_COST_TRACE
        unset LAB_FUSED LAB_FIRST_CHUNK LAB_EARLY LAB_ADAPTIVE LAB_POLICY_TRACE LAB_PREFILL_TRACE LAB_ACT LAB_EXPAND LAB_DELTA
        unset LLAMA_MTP_DRAFT_VOCAB LLAMA_MTP_DRAFT_FALLBACK
        options+=(--ctx-checkpoints 0)
        if [[ $mode == fused ]]; then
            export LAB_ADAPTIVE=1 LAB_POLICY_TRACE=1 LLAMA_MTP_DRAFT_VOCAB=65536
            overlay="$probe:${POLICY_DIR:?set POLICY_DIR}:${KV_DIR:?set KV_DIR}"
            if [[ $arm == mtp3-chunk-q4 ]]; then export LAB_FIRST_CHUNK=1; fi
            if [[ $arm == mtp3-early-q4 ]]; then export LAB_EARLY=1; fi
            if [[ $arm == mtp3-fused-q4 ]]; then
                export LAB_FUSED="${TILE:?set TILE}" LAB_PREFILL_TRACE=1
            fi
        fi
    fi
    if [[ $mode == coverage ]]; then
        overlay=${KV_DIR:?set KV_DIR}
        options+=(--ctx-checkpoints 0)
        export LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MTP_DRAFT_FALLBACK=1
        if [[ $arm == mtp3-restricted-q4 ]]; then export LLAMA_MTP_DRAFT_FALLBACK=0; fi
    fi
    if [[ $mode == depth || $mode == prompt ]]; then
        unset LAB_DELTA LAB_ACT LAB_EXPAND LAB_PREFILL_TRACE
        unset LAB_Q6 LAB_Q6_FIRST LAB_Q6_TRACE LAB_EARLY LLAMA_MTP_DRAFT_FALLBACK LLAMA_MTP_DRAFT_VOCAB
        options+=(--ctx-checkpoints 0)
        if [[ $arm == mtp* ]]; then
            export LLAMA_MTP_DRAFT_VOCAB=65536
            overlay="${KV_DIR:?set KV_DIR}:${STAGE_DIR:?set STAGE_DIR}"
            if [[ $arm == mtp3-delta-q4 || $arm == mtp3-expand-q4 ]]; then
                overlay="$probe:$overlay"
                export LAB_PREFILL_TRACE=1
                if [[ $arm == mtp3-delta-q4 ]]; then export LAB_DELTA=2 LAB_ACT=4
                else export LAB_EXPAND=1; fi
            fi
        fi
    fi
    if [[ $mode == latency || $mode == batch128 ]]; then
        unset LAB_Q6 LAB_Q6_FIRST LAB_Q6_TRACE LAB_EARLY LLAMA_MTP_DRAFT_FALLBACK
        options+=(--ctx-checkpoints 0)
        export LLAMA_MTP_DRAFT_VOCAB=65536
        overlay="${KV_DIR:?set KV_DIR}:${STAGE_DIR:?set STAGE_DIR}"
        case $arm in
            mtp1-gdn-q4)
                test -f "$probe/libggml-metal.1.dylib"
                overlay="$probe:$overlay" ;;
            mtp1-batch-q4) options+=(-b 128 -ub 128) ;;
            mtp1-nofa-q4) fa=off ;;
        esac
    fi
    if [[ $mode == q6 ]]; then
        unset LAB_Q6 LAB_Q6_FIRST LAB_Q6_TRACE LAB_EARLY LLAMA_MTP_DRAFT_FALLBACK LLAMA_MTP_DRAFT_VOCAB
        options+=(--ctx-checkpoints 0)
        if [[ $arm == mtp1-* ]]; then
            export LLAMA_MTP_DRAFT_VOCAB=65536
            overlay="${KV_DIR:?set KV_DIR}:${STAGE_DIR:?set STAGE_DIR}"
            if [[ $arm != mtp1-kv-q4 ]]; then
                overlay="$probe:$overlay"
                export LAB_Q6=four LAB_Q6_TRACE=1
            fi
            if [[ $arm == mtp1-early-q4 ]]; then export LAB_EARLY=1; fi
        fi
    fi
    if [[ $mode == public || $mode == public3 ]]; then
        unset LLAMA_MTP_DRAFT_VOCAB LLAMA_MTP_DRAFT_FALLBACK
        options=(--ctx-checkpoints 0)
    fi
    if [[ $mode == prefill || $mode == traffic || $mode == catchup ]]; then
        unset LLAMA_MTP_DRAFT_VOCAB LLAMA_MTP_DRAFT_FALLBACK
        if [[ $arm == mtp1-* ]]; then overlay=${STAGE_DIR:?set STAGE_DIR to the server timing library}; fi
        if [[ $arm == *-fresh-q4 || $arm == mtp1-short-q4 || $arm == mtp1-kv-q4 ]]; then options+=(--ctx-checkpoints 0); fi
        if [[ $arm == mtp1-short-q4 || $arm == mtp1-kv-q4 ]]; then
            if [[ $arm == mtp1-kv-q4 ]]; then overlay="${KV_DIR:?set KV_DIR to the Mojo cache build}:$overlay"
            else overlay="$probe:$overlay"; fi
            export LLAMA_MTP_DRAFT_VOCAB=65536
        fi
    fi
    if [[ $mode == inline && $arm == mtp1-* ]]; then
        overlay=${STAGE_DIR:?set STAGE_DIR to the server timing library}
        if [[ $arm == mtp1-mojo-q4 ]]; then overlay="$probe:$overlay"; export LAB_AIR_TRACE=1; fi
    fi
    if [[ $arm == mtp1-gpu-q4 ]]; then overlay=$probe; export LAB_MTP_EXT=1; fi
    if [[ ( $mode == adaptive || $mode == sustained ) && $arm == mtp* ]]; then
        switches=(--mtp-compact --mtp-tokens 3)
        if [[ $arm == mtp3-adaptive-q4 ]]; then
            switches=(--mtp-adaptive)
            export LAB_POLICY_TRACE=1
        elif [[ $arm == mtp3-cost-q4 ]]; then
            switches=(--mtp-cost)
            export LAB_COST_TRACE=1
        fi
        ./qwen serve --fresh "${switches[@]}" --port "$p" > "$out/$arm.log" 2>&1 &
    elif [[ ( $mode == public || $mode == public3 ) && $arm == mtp* ]]; then
        ./qwen serve --fresh --mtp-compact --mtp-tokens "$depth" --port "$p" > "$out/$arm.log" 2>&1 &
    else
        env LAB_TRACE_JOIN=1 LAB_PIPE="$pipe" DYLD_LIBRARY_PATH="$overlay" LAB_Q4_GROUPS="$groups" "$bin/llama-server" --host 127.0.0.1 --port "$p" \
        -m "$PWD/.cache/models/Qwen3.5-4B-Q4_K_M.gguf" --alias qwen4b -dev MTL0 -ngl 999 \
        -t 4 -tb 4 -c 4096 -np 1 -fa "$fa" --no-cache-prompt --no-warmup --offline --no-ui \
        --reasoning off ${options[@]+"${options[@]}"} > "$out/$arm.log" 2>&1 &
    fi
    pid=$!
    pids+=("$pid")
    for n in {1..400}; do
        if curl -fs --max-time 2 "http://127.0.0.1:$p/health" >/dev/null; then break; fi
        if ! kill -0 "$pid" 2>/dev/null || [[ $n == 400 ]]; then tail -10 "$out/$arm.log"; exit 1; fi
        sleep .25
    done
done
node experiments/conversation.mjs render "$out/prompts.json" 0 "$port" "$cap" "${PROMPTS:-experiments/conversation.json}"
sysctl vm.swapusage
node experiments/conversation.mjs crossover "$out/prompts.json" "$rounds" "$port" "$cap" "$(IFS=,; echo "${arms[*]}")" "$mode" |
    tee "$out/requests.partial" | jq -c --unbuffered '[.round,.task,.arm,.output_tokens,.ms,.decode_tps,.timings.draft_n_accepted]'
for arm in "${arms[@]}"; do
    if [[ $arm == mtp3-smart-q4 || $arm == mtp3-keep-q4 ]]; then
        grep -q '^LAB_HEAD \[1,' "$out/$arm.log"
        grep -q '^LAB_FILL early ' "$out/$arm.log"
    fi
    if [[ ( $mode == verify4 || $mode == verify30 ) && $arm == mtp* && $arm != mtp3-stock-q4 ]]; then
        grep -q '^LAB_STAGE \[0,4,' "$out/$arm.log"
        if [[ $arm != mtp3-kv-q4 ]]; then grep -q '^LAB_V4 ' "$out/$arm.log"; fi
    fi
    if [[ $arm == mtp3-cost-q4 ]]; then grep -q '^LAB_COST ' "$out/$arm.log"; fi
    if [[ $mode == fused || $arm == mtp3-adaptive-q4 ]]; then grep -q '^LAB_BUDGET ' "$out/$arm.log"; fi
    if [[ $arm == mtp3-early-q4 ]]; then grep -q '^LAB_FILL early' "$out/$arm.log"; fi
    if [[ $arm == mtp3-chunk-q4 ]]; then grep -q '^LAB_FIRST_CHUNK 64 ' "$out/$arm.log"; fi
    if [[ $arm == mtp3-fused-q4 ]]; then grep -q '^LAB_FUSED ' "$out/$arm.log"; fi
    if [[ $arm == mtp1-mojo-q4 || $arm == mojo-q4 ]]; then
        [[ $(grep -Eo 'LAB_AIR dispatch .* ffn_swiglu-([0-9]|[12][0-9]|3[01])$' "$out/$arm.log" | sort -u | wc -l) -eq 32 ]] ||
            { echo 'Expected Mojo dispatch on all 32 layers' >&2; exit 1; }
    fi
    if [[ $arm == *gpu-q4 || $arm == async-q4 ]]; then grep -q LAB_GPU_GREEDY "$out/$arm.log"; fi
    if [[ $arm == async-q4 ]]; then grep -q LAB_PIPE_PAIR "$out/$arm.log"; fi
    if [[ $arm == joined-q4 ]]; then
        [[ $(grep -Eo 'LAB_JOIN layer=[0-9]+' "$out/$arm.log" | sort -u | wc -l) -eq 32 ]] || { echo "Expected all 32 layers to use joined projection" >&2; exit 1; }
    fi
    if [[ $arm == groups* ]]; then grep -q "LAB_Q4_GROUPS active n=${arm:6:1}" "$out/$arm.log"; fi
    if [[ $arm == mtp1-ext-q4 ]]; then grep -q "LAB_MV_EXT active n=2" "$out/$arm.log"; fi
    if [[ $arm == mtp1-kv-q4 ]]; then grep -q 'LAB_CATCHUP rows=2$' "$out/$arm.log"; fi
    if [[ $arm == mtp1-short-q4 || $arm == mtp1-kv-q4 ]]; then grep -q 'LAB_SHORTLIST source=MTL0_Mapped enabled=1 max=65536' "$out/$arm.log"; fi
    if [[ $mode == q6 && $arm == mtp1-* ]]; then
        grep -q 'LAB_CATCHUP rows=2$' "$out/$arm.log"
        if [[ $arm != mtp1-kv-q4 ]]; then grep -q 'LAB_Q6 four token_embd.weight result_output' "$out/$arm.log"; fi
        if [[ $arm == mtp1-early-q4 ]]; then grep -q 'LAB_FILL early' "$out/$arm.log"; fi
    fi
    if [[ $mode == profile || $mode == latency || $mode == batch128 || ( ( $mode == inline || $mode == prefill || $mode == traffic || $mode == catchup || $mode == q6 || $mode == depth || $mode == prompt ) && $arm == mtp* ) ]]; then
        grep -Eo 'LAB_STAGE \[[0-9,-]+\]' "$out/$arm.log" | cut -c11- > "$out/$arm.stages"
    fi
done
jq -es --argjson rounds "$rounds" --argjson arms "${#arms[@]}" --argjson tasks "$(jq length "$out/prompts.json")" '
   length==$tasks*$arms*$rounds and all(.prompt_length_match and .output_tokens>1 and .ms>.ttft_ms and
   (.timings.cache_n//0)==0 and ((.arm|startswith("mtp")|not) or .timings.draft_n>0)) and
   (group_by([.round,.task])|all((map(.arm)|unique|length)==$arms))' "$out/requests.partial"
mv "$out/requests.partial" "$out/requests.jsonl"
sysctl vm.swapusage
