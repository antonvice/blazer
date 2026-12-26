#!/bin/sh
# Second document. Freeze the recipe before computing the floating reference.
set -eu
d=${1:?Pass a completed trial directory}
bin=.cache/native/build/bin/llama-perplexity
panel="$(cat "$d/panel" 2>/dev/null || echo 0.8b)"
case "$panel" in
    0.8b) base=.cache/models/Qwen3.5-0.8B; published="$base-UD-Q4_K_XL.gguf";;
    4b) base=.cache/models/Qwen3.5-4B; published="$base-Q4_K_M.gguf";;
    *) echo "Expected 0.8b or 4b" >&2; exit 2;;
esac
text=.cache/native/llama-src/tools/server/README.md
ref="$d/server.kld"
[ ! -e "$ref" ] || { echo "Pick an unused trial directory" >&2; exit 1; }
shasum -a 256 "$text" > "$d/server.sha256"
"$bin" -m "$base-BF16.gguf" -f "$text" -ngl 99 -c 256 -b 256 -ub 256 --chunks 16 \
    --kl-divergence-base "$ref" > "$d/bf16.kl" 2>&1
for file in "$d/fixed.gguf" "$d/blazer.gguf" "$published"; do
    echo "${file##*/}"
    log="$d/${file##*/}.kl"
    "$bin" -m "$file" -ngl 99 -c 256 -b 256 -ub 256 --chunks 16 \
        --kl-divergence-base "$ref" --kl-divergence > "$log" 2>&1
    awk '$1 ~ /^[0-9]+$/ && $3 == "±" {print $1, $8}' "$log" > "$log.chunks"
    grep -E 'Mean PPL\((Q|base)\) +:|Mean +KLD:|99.0% +KLD:|Same top p:' "$log"
done
