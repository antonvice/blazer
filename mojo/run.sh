#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export LC_ALL=C
mojo=${MOJO:-mojo}
cc=${CC:-cc}
src=${GGML_SRC:-"$HOME/.unsloth/llama.cpp"}
lib=${GGML_LIBDIR:-"$src/build/bin"}
export GGML_CPU_LIB="$lib/libggml-cpu.dylib"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="results/mojo-$stamp"
mkdir -p results

# Use the same native CPU target and static call boundary in both harnesses.
"$mojo" build -O3 --mcpu apple-m4 --emit object mojo/kernels.mojo -o "$build/kernels.o"
"$cc" -O3 -mcpu=apple-m4 -std=c11 -DWITH_MOJO bench.c dot2.S \
    "$build/kernels.o" -lm -ldl -o "$build/matvec"
"$cc" -O3 -mcpu=apple-m4 -std=c11 -DWITH_MOJO \
    -isystem "$src/ggml/include" -isystem "$src/ggml/src" -isystem "$src/ggml/src/ggml-cpu" \
    rmsnorm/bench.c rmsnorm/rmsnorm.S "$build/kernels.o" \
    -L"$lib" -lggml-base -Wl,-rpath,"$lib" -o "$build/rmsnorm"
{
    date -u
    sysctl -n machdep.cpu.brand_string
    sw_vers
    "$cc" --version
    "$mojo" --version
    shasum -a 256 "$GGML_CPU_LIB" "$lib/libggml-base.dylib" mojo/kernels.mojo
} > "$build/host.txt"

# Each run starts a fresh process. Add the run number to the existing CSV format.
for run in 1 2 3 4 5 6 7; do
    "$build/matvec" > "$build/dot.csv"
    "$build/rmsnorm" "$GGML_CPU_LIB" > "$build/norm.csv"
    for name in dot norm; do
        awk -v run="$run" 'NR == 1 {if (run == 1) print "run," $0; next} {print run "," $0}' \
            "$build/$name.csv" >> "$build/$name-all.csv"
    done
done
mkdir "$out"
mv "$build/dot-all.csv" "$out/matvec.csv"
mv "$build/norm-all.csv" "$out/rmsnorm.csv"
mv "$build/host.txt" "$out/host.txt"
echo "$out"
