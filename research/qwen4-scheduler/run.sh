#!/bin/bash
# All six orderings. Each process serves five chats after an excluded warm-up.
set -euo pipefail
d=research/qwen4-scheduler
w=.cache/q4sched
export CACHE=8192 UBATCH=512 CONTEXT=4096 TRACE=1 CHATS=${CHATS:-$d/chats.json}
unset PREFIX_MIB BLAZER_STAGED BLAZER_SSD_RESIDENCY BLAZER_PROMPT_AHEAD BLAZER_JOIN_READS
unset LLAMA_MOE_CACHE_SEED LLAMA_MOE_LAYER_MAJOR LLAMA_MOE_CACHE_DIRECT_IO BLAZER_TIME_NET
order=('stock current scheduled' 'current scheduled stock' 'scheduled stock current'
       'stock scheduled current' 'scheduled current stock' 'current stock scheduled')
for block in {0..5}; do
    for engine in ${order[$block]}; do
        log=$w/$block-$engine.log
        if [[ -f $log ]] && grep -qx "$engine unloaded 0" "$log"; then continue; fi
        if [[ "$engine" == scheduled && ! -f $w/ready ]]; then
            echo 'Waiting for frozen scheduler'
            exit 0
        fi
        args=(BLAZER_TIME_NET=0)
        if [[ "$engine" != stock ]]; then
            args=(LLAMA_MOE_CACHE_SEED=0 LLAMA_MOE_LAYER_MAJOR=0 BLAZER_PROMPT_POLICY=1 BLAZER_METAL_BANKS=1)
        fi
        if [[ "$engine" == scheduled ]]; then args+=(BLAZER_TIME_NET=1); fi
        echo "Block $block $engine $(date)"
        env "${args[@]}" node research/qwen4-ssd/run.mjs "$engine" "$((block*5))" 5 | tee "$log"
        grep -qx "$engine unloaded 0" "$log"
    done
done
