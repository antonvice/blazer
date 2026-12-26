#!/bin/bash
# Compile the timing probe only into a separate research binary.
set -euo pipefail
w=.cache/q4sched
d=research/qwen4-scheduler
src=.cache/native/llama-src/src/llama-moe-cache.cpp
mkdir -p "$w/probe"
cp "$src" "$w/preprobe.cpp"
trap 'cp "$w/preprobe.cpp" "$src"' EXIT
sed '/^        stats \& st = ids.size() <= /i\
#include "'"$PWD"'/'"$d"'/pair.inc"
' "$w/preprobe.cpp" > "$src"
[[ $(grep -c '/pair.inc' "$src") == 1 ]]
cmake --build .cache/native/build --target llama-server -j3 > "$w/probe-build.log" 2>&1 || { tail -20 "$w/probe-build.log"; exit 1; }
cp -a .cache/native/build/bin/. "$w/probe/"
cp "$w/preprobe.cpp" "$src"
trap - EXIT
cmake --build .cache/native/build --target llama-server -j3 > "$w/restore.log" 2>&1
node -e 'console.log(JSON.stringify(require("./research/qwen4-long/chats.json").slice(0,8).map(([s,n,...p])=>[s,96,...p])))' > "$w/dev.json"
export TRACE=1 CACHE=8192 UBATCH=512 CONTEXT=4096 CHATS=$w/dev.json BLAZER_PAIRS="$PWD/$w/train.csv"
export LLAMA_MOE_CACHE_SEED=0 LLAMA_MOE_LAYER_MAJOR=0 BLAZER_PROMPT_POLICY=1 BLAZER_METAL_BANKS=1
node research/qwen4-ssd/run.mjs probe 0 8 | tee "$w/calibrate.log"
wc -l "$w/train.csv"
