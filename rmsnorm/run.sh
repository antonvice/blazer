#!/bin/sh
set -eu
cd "$(dirname "$0")"
export LC_ALL=C
src=${GGML_SRC:-"$HOME/.unsloth/llama.cpp"}
lib=${GGML_LIBDIR:-"$src/build/bin"}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="../results/rmsnorm-$stamp"
cc -O3 -std=c11 -isystem "$src/ggml/include" -isystem "$src/ggml/src" -isystem "$src/ggml/src/ggml-cpu" bench.c rmsnorm.S -L"$lib" -lggml-base -Wl,-rpath,"$lib" -o ../results/rmsnorm-bench
{ date -u; sysctl -n machdep.cpu.brand_string; cc --version; shasum -a 256 "$lib/libggml-cpu.dylib" "$lib/libggml-base.dylib"; } > "$out-host.txt"
../results/rmsnorm-bench "$lib/libggml-cpu.dylib" > "$out.csv.tmp"
mv "$out.csv.tmp" "$out.csv"
cat "$out.csv"
