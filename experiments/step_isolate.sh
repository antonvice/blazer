#!/bin/bash
# Change the recurrent QKV path alone in the same interleaved profile.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?profile folder}
lib=$(cd "${2:?step library}" && pwd)
out=${3:?results}
unset LAB_SOLO LAB_STEP_TRACE
for t in explain edit extract config; do
  DYLD_LIBRARY_PATH="$lib" "$d/probe" .cache/models/Qwen3.5-4B-Q4_K_M.gguf 26 screen "$d/$t" 0000000 0002000 \
    < "$d/$t/in" > "$d/$t/isolate.jsonl" 2> "$d/$t/isolate.log"
done
node experiments/step_isolate.mjs "$d" "$out"
