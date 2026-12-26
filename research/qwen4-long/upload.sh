#!/bin/sh
# Two reversed pairs on the original development chats. Hold residency fixed.
set -eu
unset BLAZER_SSD_RESIDENCY BLAZER_STAGED CHATS
export TRACE=1 CACHE=8192 UBATCH=32 CONTEXT=512
run=research/qwen4-ssd/run.mjs
BLAZER_STAGED=1 node "$run" blazer 0 2 128
node "$run" blazer 0 2 128
node "$run" blazer 2 2 128
BLAZER_STAGED=1 node "$run" blazer 2 2 128
