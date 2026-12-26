#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
d=.cache/affine-share
mkdir -p "$d"
lib="$PWD/.cache/stock-bin"
clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I.cache/affine-flash -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  research/affine-share/screen.mm experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o .cache/affine-smart/{smart_mtp,affine_policy}.o \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/screen"
