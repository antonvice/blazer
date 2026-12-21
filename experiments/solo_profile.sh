#!/bin/bash
# A real MTP transition, then the same token positions under ordinary decode.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?new profile directory}
server=${2:-.cache/solo/probe}
mkdir "$d"
jq '{ar_story}' results/long50/inputs.json > "$d/tasks.json"
jq '.long' results/sustained/inputs.json > "$d/warm.json"
export LAB_WARM_INPUT="$d/warm.json" LAB_PROMPT_IDS=1 LAB_SMART_TRACE=1
unset LAB_KEEP_MTP LAB_GROUPS LAB_SINGLE_TURN LAB_SOLO LAB_AIR_TRACE LAB_REPLAY
cases=(plain halt split-halt split-plain)
cap=512
if [[ ${3:-} == replay ]]; then
    cases=(halt)
    cap=64
    export LAB_REPLAY=1
    jq -s '.[0] + (.[1]|to_entries|.[:4]|from_entries)' "$d/tasks.json" .cache/solo/render/prompts.json > "$d/replay.json"
    mv "$d/replay.json" "$d/tasks.json"
fi
if [[ $# == 4 ]]; then
    cases=(mojo-halt)
    export LAB_SOLO=$(jq -er .winner "$4")
    export LAB_AIR_TRACE=1
fi
url=http://127.0.0.1:18986
for name in "${cases[@]}"; do
  if curl -s --max-time 1 "$url/health" >/dev/null; then exit 1; fi
  unset LAB_SMART LAB_EARLY LLAMA_MTP_DRAFT_VOCAB LLAMA_MTP_DRAFT_FALLBACK
  if [[ $name == split-* ]]; then export LAB_GROUPS=1; fi
  libs="$PWD/$server:$PWD/.cache/traffic/kv"
  if [[ $name == mojo-halt ]]; then libs="$libs:$PWD/$3"; fi
  args=()
  if [[ $name == *halt ]]; then
      export LAB_SMART=1 LAB_EARLY=1 LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MTP_DRAFT_FALLBACK=1
      args=(--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-model .cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf)
  fi
  DYLD_LIBRARY_PATH="$libs" .cache/native/build/bin/llama-server --host 127.0.0.1 --port 18986 \
      -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf --alias qwen4b -dev MTL0 -ngl 999 \
      -t 4 -tb 4 -c 4096 -np 1 -fa on -ub 1024 --no-cache-prompt --no-warmup --offline --no-ui \
      --reasoning off --ctx-checkpoints 0 ${args[@]+"${args[@]}"} >"$d/$name.log" 2>&1 &
  pid=$!
  stop(){ kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; }
  trap stop EXIT
  trap 'exit 130' INT TERM
  for i in {1..240}; do
    if curl -fs --max-time 1 "$url/health" >/dev/null; then break; fi
    if ! kill -0 "$pid" || [[ $i == 240 ]]; then tail "$d/$name.log"; exit 1; fi
    sleep .25
  done
  node experiments/conversation.mjs "$name" "$d/tasks.json" 1 18986 "$cap" > "$d/$name.jsonl"
  stop
  trap - EXIT
  jq -c '[.arm,.output_tokens,.ms,.sha256]' "$d/$name.jsonl"
done
