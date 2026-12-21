#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?new directory}
o=${2:?results directory}
mkdir "$d"
url=http://127.0.0.1:18986
if curl -s --max-time 1 "$url/health" >/dev/null; then exit 1; fi
for arm in ordinary smart; do
    opts=(--fresh)
    if [[ $arm == smart ]]; then opts+=(--mtp-smart); fi
    LAB_SMART_TRACE=1 ./qwen serve "${opts[@]}" --port 18986 >"$d/$arm.log" 2>&1 &
    pid=$!
    stop(){ kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; }
    trap stop EXIT
    trap 'exit 130' INT TERM
    for i in {1..150}; do
        if curl -fs --max-time 1 "$url/health" >/dev/null; then break; fi
        kill -0 "$pid" || exit 1
        sleep .25
    done
    node experiments/polyglot_refresh.mjs 18986 "$d/$arm.json"
    stop
    trap - EXIT
done
cmp "$d/ordinary.json" "$d/smart.json"
grep '^LAB_REFRESH ' "$d/smart.log"
cp "$d/smart.json" "$o/refresh.json"
grep -E '^LAB_(REFRESH|HEAD|PRICE) |drafting with the full head' "$d/smart.log" > "$o/refresh.log"
