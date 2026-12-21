#!/bin/bash
set -euo pipefail
d=.cache/uzu-contrib
src=.cache/uzu-pr/crates/uzu-engine/src/backends/metal/kernel/matmul/gemm
mkdir -p "$d"
for rows in 2 4 8; do
    sed -e "s/ROWS = TAIL_BITING ? 1 : 4;/ROWS = TAIL_BITING ? 1 : $rows;/" \
        -e "s/simdgroup \* 4 + lane/simdgroup * $rows + lane/" \
        "$src/gemm_trellis_decode.metal" > "$d/body.metal"
    xcrun -sdk macosx metal -std=metal4.0 -O3 -I "$src" -I "$d" -c research/uzu-upstream/rows.metal -o "$d/rows.air"
    xcrun -sdk macosx metallib "$d/rows.air" -o "$d/$rows.metallib"
done
clang++ -std=c++20 -O3 -fobjc-arc -Iexperiments -I.cache/llama-src/vendor/nlohmann \
    -framework Metal -framework Foundation research/uzu-upstream/rows.mm -o "$d/rows"
"$d/rows"
