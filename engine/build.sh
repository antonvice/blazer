#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
root=$PWD
mojo=${MOJO:-"$root/.cache/mojo/bin/mojo"}
if [ ! -x "$mojo" ]; then mojo=${MOJO:-mojo}; fi
jobs=${JOBS:-6}
cache="$root/.cache"
reference=$cache
case "${1:-}" in
    --native) cache="$cache/native";;
    "") ;;
    *) echo 'usage: engine/build.sh [--native]' >&2; exit 2;;
esac
backend=$(sh engine/backend.sh)
metal=OFF; cuda=OFF; hip=OFF
case "$backend" in
    metal) metal=ON;;
    cuda) cuda=ON;;
    rocm) hip=ON;;
esac
echo "Blazer · $(uname -m) · $backend"
src=$(python3 engine/source.py)
obj="$cache/obj"
mkdir -p "$obj"
case "$("$mojo" --version)" in "Mojo 1.2.0 "*) ;; *) echo 'Use Mojo 1.2.0 for this pinned build.' >&2; exit 1;; esac
"$mojo" build -O3 --emit object engine/graph.mojo -o "$obj/graph.o"
"$mojo" build -O3 --emit object engine/cpu.mojo -o "$obj/cpu.o"
case "$(uname -m)" in
    arm64|aarch64)
        "$mojo" build -O3 --emit object mojo/kernels.mojo -o "$obj/arm.o"
        "$mojo" build -O3 -I mojo --emit object engine/packed_arm.mojo -o "$obj/packed.o";;
esac
configure() {
    source_dir=$1; build_dir=$2; shift 2
    cmake -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
        -DGGML_METAL="$metal" -DGGML_CUDA="$cuda" -DGGML_HIP="$hip" \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF "$@"
}
if [ "${WITH_REFERENCE:-0}" = 1 ]; then
    configure "$src" "$reference/stock-build"
    cmake --build "$reference/stock-build" --target llama-bench llama-server -j "$jobs"
    mkdir -p "$reference/stock-bin"
    rsync -a "$reference/stock-build/bin/" "$reference/stock-bin/"
fi
# Sync into a project-owned copy on each build so a changed patch starts clean.
rsync -a --checksum --exclude .git --exclude build "$src/" "$cache/llama-src/"
patch -s -d "$cache/llama-src" -p1 < engine/llama.patch
if [ "${1:-}" = --native ]; then
    "$mojo" build -O3 --emit object engine/draft.mojo -o "$obj/draft.o"
    "$mojo" build -O3 --emit object engine/bounded_draft.mojo -o "$obj/bounded.o"
    patch -s -d "$cache/llama-src" -p1 < engine/native.patch
    patch -s -d "$cache/llama-src" -p1 < engine/bounded.patch
    patch -s -d "$cache/llama-src" -p1 < engine/experts.patch
    patch -s -d "$cache/llama-src" -p1 < engine/terminal.patch
fi
configure "$cache/llama-src" "$cache/build" -DLAB_ENGINE_DIR="$root/engine" -DLAB_OBJECT_DIR="$obj"
if [ "${1:-}" = --native ]; then
    cmake --build "$cache/build" --target llama-cli llama-server -j "$jobs"
    MOJO="$mojo" sh engine/build_cli.sh "$cache/blazer"
    exit 0
fi
cmake --build "$cache/build" --target llama-bench llama-server -j "$jobs"
c++ -O2 -std=c++17 -I "$src/include" -I "$src/ggml/include" experiments/probe.cpp \
    -L"$cache/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$cache/build/bin" -o "$obj/probe"
c++ -O2 -std=c++17 -I "$src/ggml/include" -I "$src/vendor/nlohmann" engine/inspect.cpp \
    -L"$cache/build/bin" -lggml -lggml-base -Wl,-rpath,"$cache/build/bin" -o "$obj/inspect"
