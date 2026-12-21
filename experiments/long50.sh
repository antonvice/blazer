#!/bin/bash
# A fresh set of independent conversations. Change only the request budget per block.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?new run directory relative to the workspace}
build=${2:-.cache/polyglot}
mkdir "$b"
shasum -a 256 -c results/long50/frozen.sha256
export KV_DIR="$PWD/.cache/traffic/kv" SPREAD_DIR="$PWD/$build/spread"
export LAB_PROMPT_IDS=1 LAB_WARM_INPUT="$b/warm.json"
unset LAB_SINGLE_TURN SMART_BATCH
jq '.long' results/sustained/inputs.json > "$LAB_WARM_INPUT"
for block in 1:18:128 19:30:256 31:42:128 43:50:512; do
    IFS=: read -r start end cap <<< "$block"
    export PROMPTS="$b/$start.json"
    sed -n "${start},${end}p" experiments/long50.txt | jq -Rn -e --arg cap "$cap" --argjson n "$((end-start+1))" '
        [inputs|capture("^(?<cap>[0-9]+) (?<name>[a-z]+_[a-z]+) (?<msg>.+)$")|select(.cap==$cap)|
          {key:.name,value:[{role:"user",content:.msg}]}]|from_entries|select(length==$n)' > "$PROMPTS"
    date -u
    bash experiments/m4_crossover.sh "$b/set$start" "$build/smart" spread 1 "$cap"
done
date -u
