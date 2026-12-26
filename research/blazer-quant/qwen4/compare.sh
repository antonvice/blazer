#!/bin/sh
# Keep each worker separate, reverse order once. All comparisons use the same runtime.
set -eu
q=research/blazer-quant
p=.cache/quant/q4-publishers
d=.cache/quant/35b
a=$(echo "$p"/Qwen4*Ora-2.6bpw-00001*.gguf)
b="$d/Qwen4-35B-A3B-Blazer-00001-of-00002.gguf"
u=$(echo "$p"/Qwen4*UD-IQ2_XXS-00001*.gguf)
case "$1" in
    chats) python3 "$q/chats.py" "$d/chats" "$a" "$b" "$u" "$u" "$b" "$a";;
    dense)
        a=.cache/models/Qwen3.5-4B-Blazer-Q4.gguf
        b=.cache/models/Qwen3.5-4B-Blazer-M4-Q4.gguf
        python3 "$q/chats.py" .cache/quant/hwtrial/chats "$a" "$b" "$b" "$a";;
    ppl)
        mkdir "$d/ppl"
        for f in "$a" "$b" "$u"; do
            log="$d/ppl/$(basename "$f").log"
            echo "$(basename "$f")"
            LLAMA_MOE_CACHE_DIRECT_IO=1 LLAMA_MOE_CACHE_DEVICE=0 LLAMA_MOE_CACHE_IN_GRAPH=0 \
            LLAMA_MOE_CACHE_WARM=0 LLAMA_MOE_CACHE_SEED=0 LLAMA_MOE_LAYER_MAJOR=0 BLAZER_METAL_BANKS=1 \
            BLAZER_PROMPT_POLICY=1 .cache/native/build/bin/llama-perplexity -m "$f" -dev MTL0 -ngl 999 \
              -f .cache/native/llama-src/grammars/README.md -fa on --cpu-moe --moe-cache-mib 6144 \
              --no-repack --load-mode mmap --cache-type-k q8_0 --cache-type-v q8_0 \
              -c 256 -b 256 -ub 256 --chunks 4 > "$log" 2>&1 || { tail -12 "$log"; exit 1; }
            grep -E 'calculating perplexity|Final estimate' "$log"
        done;;
    *) echo 'Expected chats, dense or ppl' >&2; exit 2;;
esac
