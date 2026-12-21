#!/bin/bash
# Same local OpenAI completion protocol for stock, Mojo draft and Modular MAX.
# Usage: bash experiments/compare_max.sh NEW_DIR [ROUNDS]
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?expected a new output directory}
rounds=${2:-3}
[[ $rounds =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir "$out"
port=${BENCH_PORT:-18976}
url=http://127.0.0.1:$port
gguf="$PWD/.cache/models/Qwen3.5-4B-Q4_K_M.gguf"
model=${MAX_MODEL:-"$PWD/.cache/models/max-Qwen3.5-4B"}
max=${MAX_BIN:-"$PWD/.cache/max/bin/max"}
if [[ ! -x "$max" ]]; then max=$(command -v max || true); fi
unset LAB_VARIANT LAB_MOJO_DRAFT LAB_BOUNDED DYLD_LIBRARY_PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
pid=
stop() {
    if [[ -n "$pid" ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" || true
        pid=
    fi
}
trap stop EXIT
trap 'exit 130' INT TERM
if curl -s --max-time 2 "$url/v1/models" >/dev/null; then echo "Port is busy" >&2; exit 1; fi
status() {
    jq -n --arg state "$1" --arg reason "$2" --arg path "$model" --arg weights "${MAX_WEIGHTS:-}" \
        '{state:$state,reason:$reason,model:$path,weight_override:$weights}' > "$out/max-status.json"
}
status pending 'Waiting for reference'
for arm in stock mojo max; do
    case "$arm" in
        stock|mojo)
            bin=.cache/stock-bin
            args=()
            if [[ $arm == mojo ]]; then
                bin=.cache/native/build/bin
                export LAB_BOUNDED=1
                args=(--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16)
            fi
            "$bin/llama-server" --host 127.0.0.1 --port "$port" -m "$gguf" --alias qwen4b \
                -dev MTL0 -ngl 999 -t 4 -tb 4 -c 4096 -np 1 -fa on --no-cache-prompt \
                --no-warmup --offline --no-ui --reasoning off ${args[@]+"${args[@]}"} > "$out/$arm.log" 2>&1 &
            pid=$!
            ;;
        max)
            unset LAB_BOUNDED
            if [[ ! -x "$max" ]]; then status unavailable 'MAX executable missing'; break; fi
            if [[ ! -d "$model" ]]; then status unavailable 'Missing local model directory'; break; fi
            args=()
            if [[ -n ${MAX_WEIGHTS:-} ]]; then
                [[ -f "$MAX_WEIGHTS" ]] || { status unavailable 'Missing weight file'; break; }
                args=(--weight-path "$MAX_WEIGHTS")
            fi
            status failed 'Check max.log for startup or request failure'
            "$max" serve --model "$model" --devices gpu:0 --host 127.0.0.1 --port "$port" \
                --served-model-name qwen4b --max-length 4096 --max-batch-size 1 --no-enable-prefix-caching \
                ${args[@]+"${args[@]}"} > "$out/max.log" 2>&1 &
            pid=$!
            ;;
    esac
    for attempt in {1..900}; do
        if curl --max-time 2 -fs "$url/v1/models" | jq -e 'any(.data[]; .id=="qwen4b")' >/dev/null; then break; fi
        if ! kill -0 "$pid" 2>/dev/null || [[ $attempt == 900 ]]; then
            tail -12 "$out/$arm.log" >&2
            if [[ $arm == max ]]; then break 2; fi
            exit 1
        fi
        sleep .5
    done
    # Reuse the exact rendered non-thinking strings. Validate against stock IDs.
    if [[ $arm == stock ]]; then
        for task in edit config extract explain; do
            jq -c --arg task "$task" '{messages:[{role:"user",content:.[$task]}],
                chat_template_kwargs:{enable_thinking:false}}' experiments/real_prompts.json |
                curl -fsS "$url/apply-template" -H 'Content-Type: application/json' -d @- |
                jq -ec '.prompt | select(length>0)' > "$out/$task.json"
            jq -c '{content:.,add_special:true,parse_special:true}' "$out/$task.json" |
                curl -fsS "$url/tokenize" -H 'Content-Type: application/json' -d @- |
                jq -e --arg task "$task" --slurpfile ref results/4b-draft/requests.jsonl \
                '.tokens == (first($ref[] | select(.task==$task and .arm=="stock")).prompt)' >/dev/null
        done
    fi
    curl -fsS --max-time 300 "$url/v1/completions" -H 'Content-Type: application/json' \
        -d '{"model":"qwen4b","prompt":"A tree has","temperature":0,"max_tokens":8}' >/dev/null
    for ((r=1; r<=rounds; r++)); do
        for task in edit config extract explain; do
            jq -c --arg arm "$arm" '{model:"qwen4b", prompt:.,temperature:0,max_tokens:160,stream:false} +
                (if $arm=="max" then {return_token_ids:true,reasoning_split:false} else {cache_prompt:false} end)' \
                "$out/$task.json" |
                curl -fsS --max-time 240 "$url/v1/completions" -H 'Content-Type: application/json' -d @- -w '\n%{time_total}\n' |
                jq -ces --arg arm "$arm" --arg task "$task" --argjson r "$r" --slurpfile ref results/4b-draft/requests.jsonl '
                first($ref[] | select(.arm=="stock" and .task==$task)) as $expected |
                .[1] as $seconds | .[0] | .choices[0] as $c |
                if (.usage.prompt_tokens // 0)<=0 or (.usage.completion_tokens // 0)<=0 or
                   (.usage.prompt_tokens_details.cached_tokens // 0)!=0 or ($c.text|type)!="string"
                then error("missing generation or cached request") else
                {arm:$arm,round:$r,task:$task,seconds:$seconds,usage,
                 finish:$c.finish_reason,content:$c.text,exact_text:($c.text==$expected.content),
                 same_prompt_length:(.usage.prompt_tokens==($expected.prompt|length)),
                 same_prompt_ids:(if $c.prompt_token_ids then $c.prompt_token_ids==$expected.prompt else null end),
                 generated_ids:$c.token_ids} end' >> "$out/requests.jsonl"
        done
    done
    stop
    if [[ $arm == max ]]; then status measured 'Compare precision and output parity before interpreting latency'; fi
done
jq -es --slurpfile status "$out/max-status.json" --argjson rounds "$rounds" '
    def median: sort | length as $n | (.[($n-1)/2|floor] + .[$n/2|floor]) / 2;
    if any(.arm!="max" and (.exact_text!=true or .same_prompt_length!=true or .finish!="stop")) or
       length != ($rounds*4*(if $status[0].state=="measured" then 3 else 2 end))
    then error("incomplete reference or parity failure") else
    {max:$status[0],measurements:(group_by(.task,.arm)|map({
       task:.[0].task,arm:.[0].arm,seconds:map(.seconds)|median,generated:map(.usage.completion_tokens)|median,
       exact:all(.exact_text and .finish=="stop"),prompt_length_matches:all(.same_prompt_length),
       prompt_ids_verified:all(.same_prompt_ids==true)}))} end' "$out/requests.jsonl" > "$out/summary.json"
cat "$out/summary.json"
