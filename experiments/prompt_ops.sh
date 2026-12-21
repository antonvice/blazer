#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?working directory}
metal=$(cd "$b/metal" && pwd)
unset LAB_ACT LAB_DELTA LAB_EXPAND LAB_FUSED LAB_PREFILL_TRACE
if [[ -n ${LAB_TEST_SHARED:-} ]]; then export LAB_TEST_FUSED=1; fi
clang++ -O3 -std=c++17 -I.cache/llama-src/ggml/include -I.cache/llama-src/vendor/nlohmann \
  experiments/prompt_ops.cpp -L.cache/native/build/bin -lggml -lggml-base \
  -Wl,-rpath,"$PWD/.cache/native/build/bin" -o "$b/ops"
DYLD_LIBRARY_PATH="$metal" "$b/ops" "${2:-.cache/pipeline/tile2/gate.q4k}" \
    >"$b/ops.jsonl" 2>"$b/ops.log" || { tail -8 "$b/ops.log"; exit 1; }
if [[ -n ${LAB_TEST_FUSED:-} ]]; then
    [[ $(wc -l <"$b/ops.jsonl") -eq 8 ]]
    awk '/^CHECK/ { tile=$3; n=$4 }
         /^LAB_FUSED / { if ($2!=tile || $3!=n || n<32 || n>512 || seen[n,tile]++) exit 1; calls++ }
         END { if (calls!=24) exit 1 }' "$b/ops.log"
    exit
fi
[[ $(wc -l <"$b/ops.jsonl") -eq 20 ]]
awk '/^CHECK/ { eligible=($4>=32 && $2!="keep" && $3!="stock") }
     /^LAB_(ACT|DELTA|EXPAND) / { if (!eligible) exit 1; calls++ }
     END { if (calls!=24) exit 1 }' "$b/ops.log"
