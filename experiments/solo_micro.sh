#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
lib=$(cd "${1:?compiled solo library}" && pwd)
o=${2:?fresh scratch for timings}
mkdir "$o"
n=$(jq 'length+1' "$lib/variants.json")
clang++ -O3 -std=c++17 -I.cache/native/llama-src/ggml/include experiments/solo_bench.cpp \
    -L.cache/native/build/bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/native/build/bin" -o "$o/bench"
model=.cache/models/Qwen3.5-4B-Q4_K_M.gguf
"${MOJO_GPU:-.cache/max/bin/mojo}" build --target-accelerator=apple-m4 -O3 experiments/solo_read.mojo -o "$o/stream"
unset LAB_AIR_TRACE LAB_SOLO DYLD_LIBRARY_PATH
"$o/stream" > "$o/read1.txt"
export DYLD_LIBRARY_PATH="$lib"
LAB_AIR_TRACE=1 "$o/bench" "$model" "$n" 0 > "$o/trace.jsonl" 2> "$o/trace.log"
awk -v n="$n" '
    /^CASE/ {slot=$2; cases++}
    /LAB_AIR dispatch/ {if (slot<0) exit 1; calls[slot]++}
    END {if(cases!=3*n)exit 1; for(i=0;i<n-1;i++)if(calls[i]!=96)exit 1}
' "$o/trace.log"
rounds=${3:-$((n*3))}
[[ "$rounds" =~ ^[1-9][0-9]*$ && $((rounds%n)) == 0 ]] || exit 2
"$o/bench" "$model" "$n" "$rounds" > "$o/screen.jsonl" 2> "$o/screen.log"
slot=$(jq -sr 'map(select(.round!=null and .slot>=0)) | group_by(.slot) |
    min_by(sort_by(.ms) | (.[(length-1)/2|floor].ms+.[length/2|floor].ms)/2) | .[0].slot' "$o/screen.jsonl")
echo "Screen picked slot $slot"
"$o/bench" "$model" "$n" 48 "$slot" > "$o/pair.jsonl" 2> "$o/pair.log"
unset DYLD_LIBRARY_PATH
"$o/stream" > "$o/read2.txt"
node experiments/solo_micro.mjs "$lib" "$o" "$slot" "$rounds"
