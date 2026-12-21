#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?existing verify30 directory}
out=${2:?results directory}
phase=${3:?calibrate, parity or test}
export KV_DIR="$PWD/.cache/traffic/kv" STAGE_DIR="$PWD/.cache/m4-study/probe1/stages"
export LAB_WARM_INPUT="$b/warm.json"
test -s "$STAGE_DIR/libllama-server-impl.dylib"
test -s "$KV_DIR/libllama.1.dylib"
shasum -a 256 -c results/verify30/frozen.sha256
case "$phase" in
    calibrate)
        FOUR_HEAD=$(jq -er '.head.selected' "$out/operators.json")
        FOUR_FFN=$(jq -er '.ffn.selected' "$out/operators.json")
        export FOUR_HEAD FOUR_FFN
        PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/calibrate" "$b/metal" verify4 3 32
        node experiments/verify30_stats.mjs "$b" "$out" calibrate
        ;;
    parity)
        choice=$(jq -er '.choice' "$out/calibration.json")
        unset FOUR_FFN FOUR_HEAD
        if [[ $choice == ffn* ]]; then export FOUR_FFN="$choice"; else export FOUR_HEAD="$choice"; fi
        bash experiments/inline_parity.sh "$b/parity" "$b/metal" "$b/snap" four
        node experiments/verify4_parity.mjs "$b/parity" "$out/parity.json" "$choice"
        ;;
    test)
        FOUR_CHOICE=$(jq -er '.choice' "$out/calibration.json")
        export FOUR_CHOICE
        jq -e --arg choice "$FOUR_CHOICE" '.mode==$choice and (.states|length==4)' "$out/parity.json"
        PROMPTS=results/verify30/prompts.json bash experiments/m4_crossover.sh "$b/test" "$b/metal" verify30 1 128
        node experiments/verify30_stats.mjs "$b" "$out" final
        ;;
    *) exit 2 ;;
esac
