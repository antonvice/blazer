#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-tile
mkdir -p "$d"
patch -s -p0 -o "$d/control.mm" < research/affine/adapter.patch
patch -s -o "$d/worker.mm" "$d/control.mm" < research/affine-tile/worker.patch
lib="$PWD/.cache/stock-bin"
clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I"$d" -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$d/worker.mm" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/worker"
