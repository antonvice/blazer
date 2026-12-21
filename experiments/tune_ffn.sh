#!/bin/bash
# Use the activation and two matrices captured by ffn_metal.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?expected new output directory}
work=.cache/ffn4
mkdir "$out"
mojo=${MOJO_GPU:-.cache/max/bin/mojo}
"$mojo" --version > "$out/compiler.txt"
"$mojo" build --target-accelerator=apple-m4 -O3 experiments/ffn_gpu.mojo -o "$work/device"
for r in {1..6}; do
    "$work/device" "$work" > "$out/device-$r.txt"
    tail -1 "$out/device-$r.txt" | awk 'NF!=3 || $1!=9216 || $3>=0.0001 {exit 1}' || exit 1
    head -96 "$out/device-$r.txt" | jq -es --argjson round "$r" '
      def median: sort | (.[47]+.[48])/2;
      if length!=96 or any(length!=4 or any(.<=0)) then error("bad time samples") else
      {round:$round, median_us:(transpose|map(median/1000)),
       vs_128:(. as $m|[range(4) as $i|$m|map(.[$i]/.[2])|median])} end' -c >> "$out/timings.jsonl"
done
jq -es '
  def median: sort | (.[2]+.[3])/2;
  if length!=6 then error("missing runs") else
  {threads:[32,64,128,256], median_us:(map(.median_us)|transpose|map(median)),
   change_pct:(map(.vs_128)|transpose|map((median-1)*100)),
   wins_vs_128:(map(.vs_128)|transpose|map(map(select(.<1))|length))} end' \
    "$out/timings.jsonl" | tee "$out/summary.json"
