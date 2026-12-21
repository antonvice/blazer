#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-decode
a=research/affine-decode
lib="$PWD/.cache/stock-bin"
mkdir -p "$d"
if [[ ${1:-} != replay ]]; then bash "$a/kernels.sh" "${1:-}"; fi
if [[ ! -f .cache/affine-tile/shared4.metallib ]]; then bash research/affine-tile/kernels.sh; fi
patch -s -p0 -o "$d/base.mm" <research/affine/adapter.patch
patch -s -o "$d/control.mm" "$d/base.mm" <research/affine-tile/worker.patch
if [[ ${1:-} == probe ]]; then
  src="$a/probe.mm"
  binary=probe
else
  patch -s -o "$d/worker.mm" "$d/control.mm" <"$a/worker.patch"
  src="$d/worker.mm"
  binary=worker
  if [[ ${1:-} == replay ]]; then src="$a/replay.mm"; binary=replay; fi
fi
clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I"$d" -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$src" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/$binary"
