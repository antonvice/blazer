#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
b=.cache/uzu/air
mkdir -p "$b"
clang++ -O3 -std=c++20 -I.cache/llama-src/vendor/nlohmann experiments/uzu_table.cpp -o .cache/uzu/convert
# Mojo encodes the signature in each filename. Keep stale ABIs out of the link.
air=$(mktemp -d "$b/build-XXXXXX")
for unit in trellis qtip trellis_rows trellis_scan trellis_prefill layered; do
    prefix=
    flag=
    if [[ $unit == layered ]]; then unit=trellis_prefill; prefix=p; flag=-DLAYERED=1; fi
    .cache/max/bin/mojo build ${flag:+"$flag"} --target-accelerator=apple-m4 --emit air -O3 "experiments/$unit.mojo" -o "$air/${prefix}k.bc"
    ops=(one two four aligned)
    if [[ $unit == qtip ]]; then ops=({q,h,d,f,b,l,u,p,s,t,v,a,c,i,r,o}{26,46,47,48}); fi
    if [[ $unit == trellis_prefill ]]; then ops=({e,g,j,m,n}{26,46,47,48}); fi
    if [[ $unit == trellis_scan ]]; then ops=(scan); fi
    if [[ $unit == trellis_rows ]]; then ops=({w,x,y}{26,46,47,48} fastx26 fastx46 fastx47 fastx48 fastw46 fastw47 fastw48); fi
    for op in "${ops[@]}"; do
        kernel=("$air"/${prefix}k_${unit}_${op}_*.air)
        [[ ${#kernel[@]} == 1 && -s ${kernel[0]} ]] || { echo "Expected one kernel for $op" >&2; exit 1; }
        xcrun metallib "${kernel[0]}" -o "$b/$prefix$op.metallib"
    done
done
metal=(xcrun -sdk macosx metal -fmodules-cache-path=.cache/uzu/modules -std=metal4.0)
"${metal[@]}" -o "$b/state.metallib" experiments/trellis.metal
"${metal[@]}" -DLAB_PACKED_ROTATION=1 -o "$b/packed.metallib" experiments/trellis.metal
"${metal[@]}" -o "$b/kv8.metallib" experiments/trellis_attention.metal
lib="$PWD/.cache/stock-bin"
clang -c -mcpu=apple-m4 experiments/trellis_dot.S -o .cache/uzu/dot.o
link_worker() {
    clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
        "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
        -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$2"
}
link_worker experiments/trellis.mm .cache/uzu/qwen-s
if [[ ${1:-} == --replay ]]; then
    mkdir -p .cache/uzu/force
    link_worker experiments/trellis_force.mm .cache/uzu/force/replay
fi
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o .cache/uzu/blazer-cli
.cache/uzu/blazer-cli "$PWD" --help | grep 'blazer mirai'
mv .cache/uzu/blazer-cli .cache/native/blazer
