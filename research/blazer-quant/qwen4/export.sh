#!/bin/sh
# Run once in a fresh directory after fitting both decoder shards and verifying the source hashes.
set -eu
d=${1:?Pass a directory with part1.txt, part2.txt and scales/}
q=research/blazer-quant
p="$PWD/.cache/quant/q4-publishers"
ora=$(echo "$p"/Qwen4*Ora-2.6bpw-00001*.gguf)
unsloth=$(echo "$p"/Qwen4*UD-IQ2_XXS-00001*.gguf)
base="$d/Qwen4-35B-A3B-Blazer"
out="$base-00001-of-00002.gguf"
table="$base-00002-of-00002.gguf"
[ ! -e "$out" ] && [ ! -e "$table" ] || { echo 'Choose a fresh output directory' >&2; exit 2; }
node "$q/qwen4/plan.mjs" "$d" score
# Reserve one MiB inside Ora's routed budget to allow for header differences.
sh "$q/hardware/measure.sh" "$ora" "$d/scores.txt" 9436135424 "$d"
node "$q/qwen4/plan.mjs" "$d" plan
.cache/quant/export "$ora" "$unsloth" "$d/plan.txt" "$d/scales" "$out.partial"
ln -s "${ora%00001-of-00002.gguf}00002-of-00002.gguf" "$table"
.cache/quant/score --audit "$d/types.txt" 23388860896 "$out.partial" "$table"
mv "$out.partial" "$out"
echo "$out"
