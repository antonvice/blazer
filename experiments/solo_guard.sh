#!/bin/bash
# The existing two-position fixture also tests a required intermediate. For
# this kernel, the intermediate must be requested on the one-position shape.
set -euo pipefail
cd "$(dirname "$0")/.."
lib=$(cd "${1:?compiled library}" && pwd)
export LAB_SOLO=$(jq -er .winner "${2:?selection file}")
export LAB_AIR_TRACE=1
d=${3:?fresh working directory}
mkdir "$d"
src="$PWD/.cache/verify30/explain-ffn"
ln -s "$src/gate.q4k" "$src/up.q4k" "$d/"
head -c 20480 "$src/input.f32" > "$d/input.f32"
head -c 73728 "$src/swiglu.f32" > "$d/swiglu.f32"
sed 's/test == 0 ? 1 : 2/test == 2 ? 2 : 1/' experiments/inline_check.cpp > "$d/check.cpp"
grep -q 'test == 2 ? 2 : 1' "$d/check.cpp"
clang++ -O3 -std=c++17 -Iexperiments -I.cache/native/llama-src/ggml/include "$d/check.cpp" \
    -L.cache/native/build/bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/native/build/bin" -o "$d/check"
DYLD_LIBRARY_PATH="$lib" "$d/check" "$d" > "$d/out" 2> "$d/log"
awk '/LAB_CASE/{t=$2;cases++} /LAB_AIR dispatch/{if(t!=0)exit 1;calls++}
     END{if(cases!=3 || calls!=1)exit 1}' "$d/log"
cat "$d/out"
grep -E 'LAB_CASE|LAB_AIR' "$d/log"
