#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
a=research/affine-decode
d=.cache/affine-decode
lib="$PWD/.cache/stock-bin"
clang++ -std=c++20 -O3 -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$a/lookup.cpp" .cache/native/obj/draft.o -L"$lib" -lllama -Wl,-rpath,"$lib" -o "$d/lookup"
"$d/lookup" < "$a/chats.jsonl"
