#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?use a fresh directory}
mkdir "$d"
mojo=${MOJO_GPU:-.cache/max/bin/mojo}
"$mojo" --version > "$d/compiler.txt"
clang++ -std=c++17 -O3 -dynamiclib -I.cache/llama-src/ggml/include experiments/ffn_stock.cpp \
    -L.cache/stock-bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/stock-bin" \
    -Wl,-install_name,"$PWD/$d/stock.dylib" -o "$d/stock.dylib"
"$mojo" build --target-accelerator=apple-m4 -O3 experiments/m4_dispatch.mojo -Xlinker "$PWD/$d/stock.dylib" -o "$d/dispatch"
if [[ ${2:-} == --build-only ]]; then exit; fi
for i in {1..6}; do "$d/dispatch" .cache/ffn4 > "$d/run-$i.txt"; done
