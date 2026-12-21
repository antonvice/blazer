#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?benchmark directory}
phase=${2:?test or check}
export KV_DIR="$PWD/.cache/traffic/kv" STAGE_DIR="$PWD/.cache/m4-study/probe1/stages"
export LAB_PROMPT_IDS=1 LAB_WARM_INPUT="$b/warm.json"
shasum -a 256 -c results/polyglot/frozen.sha256
if [[ $phase == check ]]; then
    jq -s '{rivers:.[0].rivers, dinner:.[1].dinner, journal:.[2].chinese_boats, extract:.[2].extract_garden}' \
       experiments/sustained_prompts.json experiments/conversation.json results/verify30/prompts.json > "$b/check.json"
    PROMPTS="$b/check.json" bash experiments/m4_crossover.sh "$b/check" "$b/smart" smartcheck 1 64
elif [[ $phase == test ]]; then
    PROMPTS=results/polyglot/prompts.json bash experiments/m4_crossover.sh "$b/test" "$b/smart" polyglot 1 80
else exit 2
fi
