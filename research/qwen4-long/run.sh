#!/bin/sh
# Run from the checkout root. Odd blocks start with Blazer.
set -eu
unset BLAZER_STAGED
export BLAZER_SSD_RESIDENCY=1 TRACE=1 CACHE=8192 UBATCH=32 CONTEXT=1024 CHATS=research/qwen4-long/chats.json
for block in 0 1 2 3 4 5; do
    [ "$block" -ge "${1:-0}" ] || continue
    order=stock,blazer
    if [ $((block % 2)) = 1 ]; then order=blazer,stock; fi
    node research/qwen4-ssd/run.mjs "$order" "$((block * 5))" 5
done
