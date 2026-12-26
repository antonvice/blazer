#!/bin/sh
set -eu
cache="$PWD/.cache/native"
case "$(uname -s)" in
    Darwin) flags=-fblocks; ext=dylib; runtime=-lc++; relative=@executable_path;;
    *) flags=; ext=so; runtime=-lstdc++; relative='$ORIGIN';;
esac
c++ -O2 -std=c++17 $flags -I"$cache/llama-src/ggml/include" -c engine/memory.cpp -o "$cache/obj/memory.o"
"${MOJO:-.cache/mojo/bin/mojo}" build -O3 engine/cli.mojo -Xlinker "$cache/obj/memory.o" \
    -Xlinker "$cache/build/bin/libggml.$ext" -Xlinker "$cache/build/bin/libggml-base.$ext" -Xlinker "$runtime" \
    -Xlinker -rpath -Xlinker "$relative/build/bin" -Xlinker -rpath -Xlinker "$cache/build/bin" -o "$1"
