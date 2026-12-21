#!/bin/sh
# Build the experimental Metal library in isolation. Keep the released engine in place.
set -eu
cd "$(dirname "$0")/.."
root=$PWD
case "${1:-gdn-prefill}" in
    gdn-prefill|gdn-groups) trial=${1:-gdn-prefill};;
    *) echo 'usage: build_gdn_prefill.sh [gdn-prefill|gdn-groups]' >&2; exit 2;;
esac
work="$root/.cache/$trial"
src=$(python3 engine/source.py)
mkdir -p "$work/ggml" "$work/bin"
rsync -a --checksum "$src/ggml/" "$work/ggml/"
patch -s -d "$work/ggml" -p1 < "experiments/$trial.patch"
# The vendored ggml is distributed as a subproject of llama.cpp.
cat > "$work/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.14)
project(gdn_trial LANGUAGES C CXX ASM)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_subdirectory(ggml)
CMAKE
cmake -S "$work" -B "$work/metal-build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BUILD_TESTS=OFF \
    -DGGML_BUILD_EXAMPLES=OFF -DGGML_NATIVE=ON
cmake --build "$work/metal-build" --target ggml-metal -j 4
for lib in "$root"/.cache/build/bin/*; do
    case "${lib##*/}" in
        libggml-metal*.dylib) ln -sf "$work/metal-build/bin/${lib##*/}" "$work/bin/${lib##*/}";;
        *) ln -sf "$lib" "$work/bin/${lib##*/}";;
    esac
done
test -s "$work/bin/libggml-metal.dylib"
# Supply only Metal on the loader search path. All other libraries belong to the release.
mkdir -p "$work/metal-only"
for lib in "$work"/metal-build/bin/libggml-metal*.dylib; do
    ln -sf "$lib" "$work/metal-only/${lib##*/}"
done
c++ -O2 -std=c++17 -I"$src/ggml/include" -I"$src/vendor/nlohmann" \
    experiments/gdn_metal_bench.cpp -L"$root/.cache/build/bin" -lggml -lggml-base \
    -Wl,-rpath,"$root/.cache/build/bin" -o "$work/gdn-metal-bench"
