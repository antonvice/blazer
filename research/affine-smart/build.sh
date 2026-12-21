#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-smart
a=research/affine-smart
lib="$PWD/.cache/stock-bin"
mkdir -p "$d"
if [[ -z ${1:-} || ! -f "$d/delta2.metallib" || ! -f "$d/shortlist.metallib" || ! -f "$d/state.metallib" ]]; then bash "$a/kernels.sh"; fi
if [[ ! -f .cache/affine-mtp/verify2.metallib ]]; then bash research/affine-mtp/kernels.sh; fi
if [[ ! -f .cache/affine-tile/shared4.metallib ]]; then bash research/affine-tile/kernels.sh; fi
patch -s -p0 -o "$d/base.mm" <research/affine/adapter.patch
patch -s -o "$d/control.mm" "$d/base.mm" <research/affine-tile/worker.patch
patch -s -o "$d/mtp.mm" "$d/control.mm" <research/affine-mtp/worker.patch
patch -s -o "$d/worker.mm" "$d/mtp.mm" <"$a/worker.patch"
for src in smart_mtp affine_policy; do
  if [[ ! -f "$d/$src.o" || experiments/$src.mojo -nt "$d/$src.o" || experiments/smart_mtp.mojo -nt "$d/$src.o" ]]; then
    .cache/mojo/bin/mojo build -O3 -I experiments --emit object "experiments/$src.mojo" -o "$d/$src.o"
  fi
done
binary=worker
src="$d/worker.mm"
case ${1:-} in
  late|latecheck)
    mkdir -p "$d/late"
    binary=late/worker; src="$d/late/worker.mm"
    patch -s -o "$src" "$d/worker.mm" <"$a/late/worker.patch"
    if [[ $1 == latecheck ]]; then
      binary=late/check
      patch -s -o "$d/late/check.mm" "$src" <"$a/check.patch"
      src="$d/late/check.mm"
    fi;;
  replay) binary=replay; src=research/affine-mtp/replay.mm;;
  probe) binary=probe; src="$a/probe.mm";;
  check) binary=check; src="$d/check.mm"; patch -s -o "$src" "$d/worker.mm" <"$a/check.patch";;
esac
clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I"$d" -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$src" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o "$d/smart_mtp.o" "$d/affine_policy.o" \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/$binary"
