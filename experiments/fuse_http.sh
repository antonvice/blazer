#!/bin/bash
# Count launches separately so no trace work enters timed requests.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?run directory}
out=${2:?report}
port=18985
url=http://127.0.0.1:$port
if curl -s --max-time 1 "$url/health" >/dev/null; then exit 1; fi
LAB_STEP_TRACE=1 LAB_SOLO="$(jq -er .winner "$out/choice.json")" DYLD_LIBRARY_PATH="$PWD/$b/air" \
  .cache/native/build/bin/llama-server -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port "$port" --offline --no-ui -dev MTL0 -ngl 999 -fa on \
  -c 4096 -np 1 -t 4 -tb 4 -ub 1024 --temp 0 --reasoning off --ctx-checkpoints 0 --no-cache-prompt \
  --no-warmup >"$b/http.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..180}; do
    if curl -fs --max-time 2 "$url/health" >/dev/null; then break; fi
    kill -0 "$pid"
    sleep .5
done
curl -fsS "$url/v1/completions" -H 'Content-Type: application/json' \
  -d '{"prompt":"How can I grow tomatoes?","temperature":0,"max_tokens":4,"cache_prompt":false}' \
  | jq -e '.usage.completion_tokens==4'
grep '^STEP_HIT' "$b/http.log" | sort | uniq -c > "$out/http.txt"
cat "$out/http.txt"
