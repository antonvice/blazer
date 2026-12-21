#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-mtp
a=research/affine-mtp
lib="$PWD/.cache/stock-bin"
mkdir -p "$d"
if [[ -z ${1:-} ]]; then bash "$a/kernels.sh"; fi
if [[ ! -f .cache/affine-tile/shared4.metallib ]]; then bash research/affine-tile/kernels.sh; fi
patch -s -p0 -o "$d/base.mm" <research/affine/adapter.patch
patch -s -o "$d/control.mm" "$d/base.mm" <research/affine-tile/worker.patch
patch -s -o "$d/worker.mm" "$d/control.mm" <"$a/worker.patch"
binary=worker
src="$d/worker.mm"
case ${1:-} in replay|projections) binary=$1; src="$a/$1.mm";; esac
clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I"$d" -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$src" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/$binary"
