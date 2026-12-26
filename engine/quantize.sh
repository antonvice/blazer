#!/bin/sh
# Accept the first shard of a GGUF set. Always write one new GGUF.
set -eu
hardware=0
if [ "${1:-}" = --hardware ]; then hardware=1; shift; fi
if [ "$#" != 3 ]; then
    echo 'Usage: ./blazer quantize [--hardware] FLOAT.gguf IMATRIX.gguf CONTROL.gguf' >&2
    exit 2
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
score="$root/.cache/quant/score"
quantizer="$root/.cache/native/build/bin/llama-quantize"
[ -x "$score" ] && [ -x "$quantizer" ] && command -v node >/dev/null || {
    echo 'Install Node, build llama-quantize and run sh research/blazer-quant/build.sh. See research/blazer-quant/README.md.' >&2
    exit 1
}
for file do
    [ -f "$file" ] && [ -r "$file" ] || { echo "Cannot read $file" >&2; exit 2; }
done
d=$(mktemp -d "$root/.cache/quant/export-XXXXXX")
echo "Blazer Quant  ·  $d" >&2
source_file=$1
imatrix=$2
control=$3
# Match the numbered shard names expected by llama-quantize. score verifies their indices.
set -- "$source_file"
case "$source_file" in
    *-00001-of-?????.gguf) set -- "${source_file%-00001-of-*}"-?????-of-"${source_file##*-of-}";;
esac
if [ "$hardware" = 1 ] && [ "$#" -ne 1 ]; then
    echo 'Hardware profiling expects a single dense source file. Use the Qwen4 research workflow for routed experts.' >&2
    exit 2
fi
"$score" "$@" "$imatrix" > "$d/scores.txt"
set -- "$control"
case "$control" in
    *-00001-of-?????.gguf) set -- "${control%-00001-of-*}"-?????-of-"${control##*-of-}";;
esac
"$score" --inventory "$@" > "$d/control.txt"
limit=0
for part do limit=$((limit + $(wc -c < "$part"))); done
bytes=$(awk 'NR==FNR {if ($1 != "#") want[$1]=1; next}
    $1 in want {n+=$3; delete want[$1]}
    END {for (key in want) {print "Missing control tensor",key > "/dev/stderr"; exit 1}
         printf "%.0f",n}' "$d/scores.txt" "$d/control.txt")
if [ "$hardware" = 1 ]; then
    sh "$root/research/blazer-quant/hardware/measure.sh" "$source_file" "$d/scores.txt" "$bytes" "$d"
else
    node "$root/research/blazer-quant/recipe.mjs" "$d/scores.txt" "$bytes" > "$d/types.txt"
fi
"$quantizer" --imatrix "$imatrix" --tensor-type-file "$d/types.txt" "$source_file" "$d/candidate.gguf" Q4_K_M 4 \
    > "$d/export.log" 2>&1 || { tail -10 "$d/export.log" >&2; exit 1; }
"$score" --audit "$d/types.txt" "$limit" "$d/candidate.gguf" >&2
mv "$d/candidate.gguf" "$d/blazer.gguf"
echo "$d/blazer.gguf"
