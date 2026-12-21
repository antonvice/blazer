#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?new verification directory}
mkdir "$d"
export LAB_SMART_TRACE=1
unset LAB_KEEP_MTP
cli=(./qwen)
if [[ -n ${TEST_CLI:-} ]]; then cli=("$TEST_CLI" "$PWD"); fi
"${cli[@]}" --help | grep -q -- '--mtp-smart'
reject() {
    if "${cli[@]}" "$@" >"$d/error" 2>&1; then echo "Unexpected success $*"; exit 1; fi
    grep -q 'qwen:' "$d/error"
}
reject chat --mtp-smart
reject run a --mtp-smart --device cpu
reject run a --mtp-smart --mtp-tokens 1
reject run a --mtp-smart --mtp-adaptive
reject serve --mtp-smart --mtp-cost
reject run a --mtp-smart --model /tmp/nonexistent.gguf
reject serve --mtp-smart --draft
"${cli[@]}" run "Explain the water cycle in detail to a curious child." --mtp-smart --tokens 32 >"$d/reply" 2>"$d/run.log"
test -s "$d/reply"
grep -q '^LAB_HEAD \[1,' "$d/run.log"
url=http://127.0.0.1:18986
if curl -s --max-time 1 "$url/health" >/dev/null; then exit 1; fi
"${cli[@]}" serve --mtp-smart --port 18986 >"$d/serve.log" 2>&1 &
pid=$!
stop(){ kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; }
trap stop EXIT
trap 'exit 130' INT TERM
for i in {1..150}; do
    if curl -fs --max-time 1 "$url/health" >/dev/null; then break; fi
    kill -0 "$pid" || exit 1
    sleep .25
done
for n in 1 32 32; do
    jq -nc --argjson n "$n" '{model:"qwen4b",prompt:"Explain three ways to plan a week with changing schedules.",temperature:0,max_tokens:$n,cache_prompt:false}' |
        curl --max-time 90 -fsS "$url/v1/completions" -H "Content-Type: application/json" --data-binary @- |
        jq -ce --argjson n "$n" 'select(.timings.cache_n==0 and .usage.completion_tokens==$n)' >>"$d/outputs.jsonl"
done
jq -es 'length==3 and .[1].choices[0].text==.[2].choices[0].text and .[1].timings.draft_n>0' "$d/outputs.jsonl"
test "$(grep -c '^LAB_HEAD \[1,' "$d/serve.log")" == 3
echo "CLI and server checks passed"
