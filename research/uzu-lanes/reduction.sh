#!/bin/bash
# Compare MAX warp.sum against the explicit Apple reduction on the same inputs.
set -euo pipefail
d=.cache/uzu/lanes
w=$(mktemp -d "$d/warp-XXXXXX")
mkdir "$w/warp" "$w/air"
sed -e '/from max.gpu import global_idx/a\
from max.gpu.primitives import warp
' -e 's/external_call\["air.simd_sum.f32", Float32\](value)/warp.sum(value)/' \
  experiments/trellis_scan.mojo > "$w/warp/trellis_scan.mojo"
grep -q 'return warp.sum(value)' "$w/warp/trellis_scan.mojo"
cp experiments/trellis_scan.mojo "$w/air/"
for op in air warp; do
    .cache/max/bin/mojo build -O3 -I experiments --target-accelerator=apple-m4 --emit air "$w/$op/trellis_scan.mojo" -o "$w/$op/k.bc"
    kernel=("$w/$op"/k_trellis_scan_scan_*.air)
    xcrun metallib "${kernel[0]}" -o "$w/$op.metallib"
    /opt/homebrew/opt/llvm/bin/llvm-dis "${kernel[0]}" -o "$w/$op.ll"
    echo "$op"
    grep -E 'call .*@air\.' "$w/$op.ll" | sed -E 's/.*@([^ (]+).*/\1/' | LC_ALL=C sort | uniq -c
done
sed "s|.cache/uzu/air/scan.metallib|$w/warp.metallib|" experiments/trellis.mm >"$w/trellis.mm"
cp experiments/trellis_force.mm "$w/"
lib="$PWD/.cache/stock-bin"
clang++ -Iexperiments -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
    "$w/trellis_force.mm" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
    -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$w/replay"
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_TILE=1024
export LAB_SCAN=1 LAB_STATE="$d/packed.metallib" LAB_STOP=0
"$w/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753}
