#!/bin/bash
# Time one fresh, greedy request. Keep chat formatting and tokenization outside curl's timer.
set -euo pipefail
cd "$(dirname "$0")/.."
socket=$1
task=$2
post() {
    curl -fsS --max-time 180 --unix-socket "$socket" "http://localhost/$1" \
        -H 'Content-Type: application/json' --data-binary @- "${@:2}"
}
prompt=$(jq -ec --arg task "$task" '
    {messages:[{role:"user",content:(.[$task] // error("unknown task"))}],
     chat_template_kwargs:{enable_thinking:false}}' "${3:-experiments/real_prompts.json}" |
    post apply-template | jq -ec '{content:.prompt,add_special:true,parse_special:true}' |
    post tokenize | jq -ec '.tokens')
jq -cn --argjson prompt "$prompt" '{
    prompt:$prompt, n_predict:160, temperature:0, cache_prompt:false, return_tokens:true
}' | post completion -w '\n%{time_total}\n' |
    jq -ces --arg task "$task" --argjson prompt "$prompt" '
    .[1] as $seconds | .[0] |
    if .timings.prompt_n != ($prompt|length) or (.timings.cache_n // 0) != 0
       or (.tokens|length) == 0 or .truncated then error("invalid fresh request") else
    {task:$task, seconds:$seconds, prompt:$prompt, content, tokens, stop_type, timings} end'
