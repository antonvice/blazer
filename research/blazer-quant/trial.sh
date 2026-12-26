#!/bin/sh
# Run from the repository root, one model process at a time.
set -eu
bin=.cache/native/build/bin
src=.cache/native/llama-src
panel="${1:-0.8b}"
case "$panel" in
    0.8b) base=.cache/models/Qwen3.5-0.8B; published="$base-UD-Q4_K_XL.gguf";;
    4b) base=.cache/models/Qwen3.5-4B; published="$base-Q4_K_M.gguf";;
    *) echo "Expected 0.8b or 4b" >&2; exit 2;;
esac
d=$(mktemp -d .cache/quant/qwen-XXXXXX)
echo "$d"
echo "$panel" > "$d/panel"
cal="$src/tools/cli/README.md"
evalset="$src/grammars/README.md"
shasum -a 256 "$cal" "$evalset" > "$d/inputs.sha256"
"$bin/llama-imatrix" -m "$base-BF16.gguf" -f "$cal" -o "$d/cal.gguf" -ngl 99 \
    -c 256 -b 256 -ub 256 --chunks 8 --no-ppl > "$d/imatrix.log" 2>&1
"$bin/llama-quantize" --imatrix "$d/cal.gguf" "$base-BF16.gguf" "$d/fixed.gguf" Q4_K_M 4 > "$d/fixed.log" 2>&1
candidate=$(./blazer quantize "$base-BF16.gguf" "$d/cal.gguf" "$d/fixed.gguf")
ln "$candidate" "$d/blazer.gguf"
cp "${candidate%/*}/scores.txt" "${candidate%/*}/types.txt" "$d/"
.cache/quant/score --inventory "$d/fixed.gguf" > "$d/fixed.txt"
.cache/quant/score --inventory "$d/blazer.gguf" > "$d/blazer.txt"
for file in "$d/fixed.gguf" "$d/blazer.gguf" "$published" "$base-BF16.gguf"; do
    echo "$file $(wc -c < "$file")"
    log="$d/$(basename "$file").ppl"
    "$bin/llama-perplexity" -m "$file" -f "$evalset" -ngl 99 -c 256 -b 256 -ub 256 --chunks 8 > "$log" 2>&1
    grep 'Final estimate' "$log"
done
