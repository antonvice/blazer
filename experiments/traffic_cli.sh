#!/bin/bash
# Exercise the public CLI, including the out-of-subset fallback and a second microbatch.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1
mkdir "$out"
unset DYLD_LIBRARY_PATH LAB_MOJO_DRAFT LAB_BOUNDED LAB_VARIANT LAB_PIPE LLAMA_MTP_DRAFT_VOCAB LLAMA_MTP_DRAFT_FALLBACK
reject() {
    local code=0
    ./qwen "$@" >"$out/reject.log" 2>&1 || code=$?
    [[ $code == 2 ]] && grep -Eq 'requires the default 4B|independent run|Choose one draft' "$out/reject.log"
}
reject chat --fresh
reject run hi --mtp-compact --device cpu
reject run hi --mtp-compact --mtp-model other.gguf
reject run hi --mtp-compact --model other.gguf
reject run hi --mtp-compact --draft
reject run hi --mtp-compact --mtp-tokens 4
reject run hi --mtp-compact --mojo-ffn
./qwen run --mtp-compact --fresh --tokens 12 "Why do clouds stay in the sky?" >"$out/run.txt" 2>"$out/run.log"
grep -q 'LAB_CATCHUP rows=2' "$out/run.log"
test -s "$out/run.txt"
port=18987
url=http://127.0.0.1:$port
pid=
stop() {
    if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; pid=; fi
}
trap stop EXIT
trap 'exit 130' INT TERM
jq -n --slurpfile p experiments/conversation.json '{
  chat:$p[0].followup,
  language:[{role:"user",content:"请用中文解释为什么城市里的树木能在炎热的夏天帮助街道降温。请举两个日常生活中的例子，尽量让小朋友也能明白。"}],
  long:[{role:"user",content:(([range(1;43)|"Item \(.) arrived at the blue warehouse on Monday morning."]|join("\n"))+"\nItem 43 arrived at the green warehouse on Tuesday. Which item arrived last? Give the item number, warehouse and day.")}]
}' > "$out/tasks.json"
for arm in plain compact two three cached; do
    if curl -s --max-time 2 "$url/health" >/dev/null; then echo 'port in use' >&2; exit 1; fi
    options=(--fresh)
    tasks=(chat language long again)
    if [[ $arm == compact ]]; then options+=(--mtp-compact); fi
    if [[ $arm == two ]]; then options+=(--mtp-compact --mtp-tokens 2); fi
    if [[ $arm == three ]]; then options+=(--mtp-tokens 3 --mtp-compact); fi
    if [[ $arm == cached ]]; then options=(--mtp-compact); tasks=(chat again); fi
    ./qwen serve --port "$port" "${options[@]}" >"$out/$arm.log" 2>&1 &
    pid=$!
    for n in {1..240}; do
        if curl -fs --max-time 2 "$url/health" >/dev/null; then break; fi
        if ! kill -0 "$pid" 2>/dev/null || [[ $n == 240 ]]; then tail -12 "$out/$arm.log"; exit 1; fi
        sleep .25
    done
    for task in "${tasks[@]}"; do
        jq --arg k "$task" '{model:"qwen4b",messages:(.[$k]//.chat),temperature:0,max_tokens:24,chat_template_kwargs:{enable_thinking:false}}' "$out/tasks.json" |
            curl -fsS --max-time 180 "$url/v1/chat/completions" -H 'Content-Type: application/json' --data-binary @- > "$out/$arm-$task.json"
        jq -e --arg arm "$arm" --arg k "$task" --slurpfile ref "$out/plain-$task.json" '
            (if $arm=="cached" and $k=="again" then .timings.cache_n>0 else .timings.cache_n==0 end) and
            .usage.completion_tokens>1 and
            (.choices[0].message.content|length)>0 and .choices[0].message.content==$ref[0].choices[0].message.content and
            (if $arm!="plain" then .timings.draft_n>0 else (.timings.draft_n//0)==0 end) and
            (if $k=="long" then .usage.prompt_tokens>512 else true end)' "$out/$arm-$task.json" || exit 1
    done
    stop
done
grep -q 'LAB_CATCHUP rows=512' "$out/compact.log"
grep -q 'LAB_CATCHUP rows=3$' "$out/two.log"
grep -q 'LAB_CATCHUP rows=4$' "$out/three.log"
grep -q 'drafting with the full head' "$out/compact.log"
jq -se '.[0].choices[0].message.content==.[1].choices[0].message.content' "$out/compact-chat.json" "$out/compact-again.json"
jq -c '{case:(input_filename|split("/")|last|split(".")[0]),
       prompt:.usage.prompt_tokens, output:.usage.completion_tokens,
       cached:.timings.cache_n, proposed:.timings.draft_n, accepted:.timings.draft_n_accepted,
       text:.choices[0].message.content}' "$out"/{plain,compact,two,three,cached}-*.json |
  jq -s --rawfile cli "$out/run.txt" --rawfile log "$out/compact.log" \
    '{cli:$cli, fallback:($log|match("[0-9]+ of [0-9]+ prompt tokens outside the draft head subset, drafting with the full head").string),
      batches:[$log|scan("LAB_CATCHUP rows=[0-9]+")|split("=")[1]|tonumber], requests:.}' >"$out/cli.json"
jq -e '.requests|length==18' "$out/cli.json"
