#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
lib="$PWD/.cache/native/build/bin"
mkdir -p .cache/quant
c++ -std=c++17 -Wall -Wextra -I.cache/native/llama-src/ggml/include research/blazer-quant/score.cpp \
    -L"$lib" -lggml-base -Wl,-rpath,"$lib" -o .cache/quant/score
c++ -O3 -std=c++17 -Wall -Wextra -I.cache/native/llama-src/ggml/include -I.cache/native/llama-src/vendor/nlohmann \
    research/blazer-quant/hardware/profile.cpp -L"$lib" -lggml -lggml-base -Wl,-rpath,"$lib" -o .cache/quant/profile
