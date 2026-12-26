#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
d=.cache/quant
lib="$PWD/.cache/native/build/bin"
src=research/blazer-quant/qwen4
mkdir -p "$d"
"${MOJO:-.cache/mojo/bin/mojo}" build -O3 --emit object "$src/fit.mojo" -o "$d/fit.o"
c++ -O3 -std=c++17 -Wall -Wextra -I.cache/native/llama-src/ggml/include "$src/fit.cpp" "$d/fit.o" \
    -L"$lib" -lggml-base -Wl,-rpath,"$lib" -o "$d/fit"
c++ -O3 -std=c++17 -Wall -Wextra -I.cache/native/llama-src/ggml/include "$src/export.cpp" \
    -L"$lib" -lggml-base -Wl,-rpath,"$lib" -o "$d/export"
