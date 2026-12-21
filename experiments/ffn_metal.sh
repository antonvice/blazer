#!/bin/bash
# Usage: bash experiments/ffn_metal.sh NEW_DIRECTORY
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?expected a new directory}
mkdir "$out"
work=.cache/ffn4
mkdir -p "$work"
model=.cache/models/Qwen3.5-4B-Q4_K_M.gguf
flags=(-std=c++17 -O3 -I.cache/llama-src/ggml/include -I.cache/llama-src/include
       -I.cache/llama-src/vendor/nlohmann -L.cache/stock-bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/stock-bin")
clang++ experiments/metal_profile.cpp "${flags[@]}" -lllama -o "$work/capture"
.cache/mojo/bin/mojo build -O3 --emit object experiments/ffn_pack.mojo -o "$work/pack.o"
clang++ -fobjc-arc -framework Foundation -framework Metal experiments/ffn_metal.mm "$work/pack.o" \
    "${flags[@]}" -o "$work/bench"
jq -c 'select(.arm=="stock" and .task=="explain" and .round==1)' results/4b-draft/requests.jsonl |
    "$work/capture" "$model" "$work" > "$out/capture.json" 2>"$work/capture.log"
shasum -a 256 "$model" "$work"/*.{q4k,f32} .cache/stock-bin/libggml-metal.dylib \
    experiments/{ffn_metal.mm,ffn_pack.mojo,ffn_q4k.metal,ffn_packed.metal,metal_profile.cpp} > "$out/sha256.txt"
for r in {1..6}; do
    order='q4k packed'
    if ((r%2==0)); then order='packed q4k'; fi
    for kind in $order; do
        args=()
        if [[ $kind == packed ]]; then args=(--pack); fi
        "$work/bench" "$work" "experiments/ffn_$kind.metal" ${args[@]+"${args[@]}"} 2>"$work/$kind.log" |
            jq -ec --argjson round "$r" '.+{round:$round}' >> "$out/observations.jsonl"
    done
done
jq -es '
  def median: sort | length as $n | (.[($n-1)/2|floor] + .[$n/2|floor]) / 2;
  if length!=12 or any((.pairs_us|length)!=80 or .stock.relative_l2>1e-4 or .fused.relative_l2>1e-4)
  then error("bad runs") else group_by(.packed) | map({
    packed:.[0].packed, bytes:.[0].metal_weight_bytes,
    stock_us:map(.pairs_us|map(.[0])|median)|median,
    fused_us:map(.pairs_us|map(.[1])|median)|median,
    prepare_us:map(.prepare_us)|median,
    max_abs:map(.fused.max_abs)|max,relative_l2:map(.fused.relative_l2)|max,
    ratios:map(.pairs_us|map(.[1]/.[0])|median)
  } | .+{change_pct:(((.ratios|median)-1)*100), wins:(.ratios|map(select(.<1))|length)}) end
' "$out/observations.jsonl" | tee "$out/summary.json"
