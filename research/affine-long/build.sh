#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-long
a=research/affine-long
s=.cache/affine-smart
lib="$PWD/.cache/stock-bin"
mkdir -p "$d"
if [[ -z ${1:-} ]]; then
  bash research/affine-smart/build.sh late
  bash "$a/kernels.sh"
fi
patch -s -o "$d/worker.mm" "$s/late/worker.mm" <"$a/worker.patch"
src="$d/worker.mm"; bin=worker
if [[ ${1:-} == check ]]; then src="$a/check.mm"; bin=check; fi
clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I"$d" -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$src" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o "$s/smart_mtp.o" "$s/affine_policy.o" \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/$bin"
