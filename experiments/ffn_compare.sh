#!/bin/bash
# First run ffn_metal.sh to extract the original 4B layer and reference.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?expected new output directory}
work=.cache/ffn4
mkdir "$out"
mojo=${MOJO_GPU:-.cache/max/bin/mojo}
"$mojo" --version > "$out/compiler.txt"
clang++ -std=c++17 -O3 -dynamiclib -I.cache/llama-src/ggml/include experiments/ffn_stock.cpp \
    -L.cache/stock-bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/stock-bin" \
    -Wl,-install_name,"$PWD/$work/stock.dylib" -o "$work/stock.dylib"
"$mojo" build --target-accelerator=apple-m4 -O3 experiments/ffn_compare.mojo \
    -Xlinker "$PWD/$work/stock.dylib" -o "$work/compare"
if [[ ${2:-} == --build-only ]]; then exit; fi
for round in {1..6}; do
    "$work/compare" "$work" > "$out/pairs-$round.txt"
    tail -1 "$out/pairs-$round.txt" | awk 'NF!=3 || $1!=9216 || $3>=0.0001 {exit 1}'
    head -96 "$out/pairs-$round.txt" | jq -ces --argjson round "$round" '
      def median: sort | (.[47]+.[48])/2;
      if length!=96 or any(length!=4 or any(.<=0)) then error("bad time samples") else
      {round:$round, median_us:(transpose|map(median/1000)),
       mojo_vs_stock:(map(.[1]/.[0])|median), two_vs_stock:(map(.[2]/.[0])|median),
       two_vs_one:(map(.[2]/.[1])|median), cached_vs_stock:(map(.[3]/.[0])|median),
       cached_vs_two:(map(.[3]/.[2])|median)} end' >> "$out/timings.jsonl"
done
jq -es '
  def median: sort | (.[2]+.[3])/2;
  def stats: {time_change_pct:((median-1)*100), wins:(map(select(.<1))|length)};
  if length!=6 then error("missing runs") else
  {arms:["stock","mojo","mojo_two_rows","mojo_two_cached"],median_us:(map(.median_us)|transpose|map(median)),
   mojo_vs_stock:(map(.mojo_vs_stock)|stats), two_vs_stock:(map(.two_vs_stock)|stats),
   two_vs_one:(map(.two_vs_one)|stats), cached_vs_stock:(map(.cached_vs_stock)|stats),
   cached_vs_two:(map(.cached_vs_two)|stats)} end' "$out/timings.jsonl" | tee "$out/summary.json"
