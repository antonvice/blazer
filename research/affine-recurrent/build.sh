#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
a=research/affine-recurrent
d=.cache/affine-recurrent
mkdir -p "$d"
if [[ ! -f .cache/affine-flash/worker.mm ]]; then bash research/affine-flash/build.sh; fi
patch -s -o "$d/worker.mm" .cache/affine-flash/worker.mm < "$a/worker.patch"
lib="$PWD/.cache/stock-bin"
src="$d/worker.mm"; bin=worker
if [[ ${1:-} == replay ]]; then src="$a/replay.mm"; bin=replay; fi
if [[ ${1:-} == tiles ]]; then
  src="$a/tiles.mm"; bin=tiles
  sed 's/    Run(const Tape/    Run()=default; Run(const Tape/' .cache/affine-long/worker.mm > "$d/probe.mm"
fi
clang++ -I"$d" -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$src" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o .cache/affine-smart/{smart_mtp,affine_policy}.o \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/$bin"
