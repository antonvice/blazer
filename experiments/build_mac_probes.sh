#!/bin/sh
# Compile release diagnostics against the same ABI as the local engine.
set -eu
cd "$(dirname "$0")/.."
src=$(python3 engine/source.py)
lib="$PWD/.cache/build/bin"
obj="$PWD/.cache/obj"
mkdir -p "$obj"
c++ -O2 -std=c++17 -Wno-deprecated-declarations \
    -I"$src/include" -I"$src/ggml/include" -I"$src/vendor/nlohmann" \
    experiments/release_probe.cpp -L"$lib" -lllama -lggml -lggml-base \
    -Wl,-rpath,"$lib" -o "$obj/release-probe"
