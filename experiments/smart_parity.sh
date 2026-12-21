#!/bin/bash
# One identical forced shutdown point. Only the control keeps advancing draft KV.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?benchmark directory}
o=${2:?results directory}
export SMART_DIR="$PWD/$b/diagnostic" KV_DIR="$PWD/.cache/traffic/kv"
export LAB_PROMPT_IDS=1 LAB_WARM_INPUT="$b/warm.json" BENCH_PORT=18986
if [[ ! -s $SMART_DIR/libllama-server-impl.dylib ]]; then
    node experiments/build_smart.mjs "$SMART_DIR" diagnostic
fi
d="$b/parity"
mkdir "$d"
jq '{rivers,dinner}' "$b/check.json" >"$d/tasks.json"
export PROMPTS="$d/tasks.json"
for arm in control off; do
    unset LAB_KEEP_MIRROR
    if [[ $arm == control ]]; then export LAB_KEEP_MIRROR=1; fi
    export LAB_VERIFY_DUMP="$PWD/$d/$arm"
    bash experiments/conversation.sh "$d/$arm" mtp3-smart-q4 1 64
done
node experiments/smart_parity.mjs "$d" "$o/parity.json"
