#!/bin/bash
# Optional research target. The installed v0.01 binary is untouched.
set -euo pipefail
cd "$(dirname "$0")/../.."
a=research/affine
d=.cache/affine
mkdir -p "$d"
out=$(mktemp -d "$d/air-XXXXXX")
.cache/max/bin/mojo build --target-accelerator=apple-m4 --emit air -O3 experiments/affine.mojo -o "$out/k.bc"
for op in a2 a4; do xcrun metallib "$out"/k_affine_${op}_*.air -o "$d/$op.metallib"; done
patch -s -p0 -o "$d/worker.mm" < "$a/adapter.patch"
lib="$PWD/.cache/stock-bin"
link_worker() {
  clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I"$d" -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
    "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
    -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/$2"
}
link_worker "$d/worker.mm" worker
link_worker "$a/probe.mm" probe
