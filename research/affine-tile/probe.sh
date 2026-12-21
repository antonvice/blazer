#!/bin/bash
set -eu
d=.cache/affine-tile
mlx=$(echo .cache/bench001/lm/lib/python*/site-packages/mlx)
clang++ -mmacosx-version-min=26.2 -std=c++20 -O3 -Iexperiments -I.cache/llama-src/vendor/nlohmann -I"$mlx/include" -I"$mlx/include/metal_cpp" \
  research/affine-tile/probe.cpp -L"$mlx/lib" -lmlx -Wl,-rpath,"$PWD/$mlx/lib" \
  -framework Metal -framework Foundation -o "$d/probe"
