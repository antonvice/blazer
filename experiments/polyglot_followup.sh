#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?benchmark directory}
o=${2:?results directory}
shasum -a 256 -c results/polyglot/followup.sha256
export KV_DIR="$PWD/.cache/traffic/kv" SPREAD_DIR="$PWD/$b/spread"
export LAB_PROMPT_IDS=1 LAB_WARM_INPUT="$b/warm.json"
node experiments/build_smart.mjs "$SPREAD_DIR" spread
PROMPTS=results/polyglot/followup-prompts.json bash experiments/m4_crossover.sh "$b/followup" "$b/smart" spread 1 80
node experiments/polyglot_ids.mjs "$b/followup/prompts.json"
node experiments/polyglot_stats.mjs "$b" "$o" followup
