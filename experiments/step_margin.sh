#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?fresh diagnostic directory}
lib=${2:?step library}
out=${3:?result folder}
node experiments/build_step_margin.mjs "$d" "${4:-.cache/solo/replay-probe}" "${5:-.cache/polyglot/smart}"
for choice in 0000000 0002000 0000010 0002010; do
    jq -n --arg winner "$choice" '{winner:$winner}' > "$d/$choice.json"
    LAB_SCORE_DIR="$PWD/$d/$choice" bash "$d/margin.sh" "$d/$choice" "$d" "$lib" "$d/$choice.json"
done
node experiments/step_margin.mjs "$d" "$out"
