#!/bin/bash
# One server per configuration, launched from the checkout root.
set -euo pipefail
d=.cache/q4ctx
mkdir -p "$d"
node research/qwen4-context/inputs.mjs
export TRACE=1 CHATS=$d/docs.json CONTEXT=5120 CACHE=8192 UBATCH=512
export BLAZER_METAL_BANKS=0 BLAZER_JOIN_READS=0 LLAMA_MOE_LAYER_MAJOR=0 LLAMA_MOE_CACHE_SEED=0 BLAZER_PROMPT_AHEAD=0 BLAZER_PROMPT_POLICY=1
model=$(ls .cache/q4moe/Qwen4-35B*XL-00001-of-00002.gguf)
request(){
    node research/qwen4-ssd/run.mjs blazer "$2" 1 | tee "$d/$1.log"
}
auto_cache(){
    .cache/native/blazer "$PWD" run --model "$model" --context "$CONTEXT" --auto --memory-mib "$2" \
        --cache-type-k f16 --cache-type-v f16 --explain >"$d/$1.plan" 2>&1
    local size
    size=$(sed -n 's/.*--moe-cache-mib, \([0-9]*\).*/\1/p' "$d/$1.plan")
    [[ "$size" =~ ^[0-9]+$ && "$size" -ge 2600 ]]
    CACHE=$size request "$1" "$3"
}
case "${1:-all}" in
    policies)
        UBATCH=32 BLAZER_PROMPT_POLICY=0 LLAMA_MOE_CACHE_SEED=1 request base 1
        BLAZER_PROMPT_POLICY=0 request wide512 1
        BLAZER_PROMPT_POLICY=0 UBATCH=2048 request wide2048 1
        request counts 1
        BLAZER_PROMPT_POLICY=2 request neural 1
        BLAZER_PROMPT_POLICY=2 BLAZER_PROMPT_AHEAD=8 request ahead 1
        ;;
    banks)
        BLAZER_METAL_BANKS=1 request banks 1
        BLAZER_METAL_BANKS=1 BLAZER_JOIN_READS=1 request join 1
        ;;
    split16)
        size=$(sed -n 's/.*--moe-cache-mib, \([0-9]*\).*/\1/p' "$d/sixteen.plan")
        [[ "$size" =~ ^[0-9]+$ && "$size" -ge 2600 ]]
        CACHE=$size CONTEXT=17408 BLAZER_METAL_BANKS=1 request split16 3
        ;;
    budgets|all)
        CACHE=4096 request small 1
        auto_cache planned 14336 1
        ;;
    long) ;;
    *) echo "Choose policies, banks, budgets, long, split16 or all (budgets + long)" >&2; exit 2 ;;
esac
if [[ "${1:-all}" == long || "${1:-all}" == all ]]; then
    CONTEXT=9216 auto_cache eight 14336 2
    CONTEXT=17408 auto_cache sixteen 14336 3
fi
