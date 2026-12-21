#!/bin/bash
# One resident process at a time. Keep snapshots and tracing out of the latency trial.
set -euo pipefail
cd "$(dirname "$0")/.."
b=${1:?new directory relative to the workspace}
o=${2:?results directory}
smart=${3:-.cache/polyglot/spread}
snap=${4:-.cache/verify30/snap}
mkdir "$b"
node experiments/build_handoff.mjs "$b/model"
clang++ -std=c++17 -O2 experiments/handoff_test.cpp "$b/model/handoff.o" -o "$b/unit"
"$b/unit"
unset LAB_DIRECT LAB_TRIM_PENDING LAB_HANDOFF_TRACE LAB_SINGLE_TURN LAB_KEEP_MTP FOUR_HEAD FOUR_FFN
export BENCH_PORT=18986 LAB_PROMPT_IDS=1
export LAB_WARM_INPUT="$b/warm.json"
jq '.long' results/sustained/inputs.json > "$LAB_WARM_INPUT"
LAB_DIRECT=1 LAB_TRIM_PENDING=1 LAB_HANDOFF_TRACE=1 KV_DIR="$PWD/.cache/traffic/kv" \
    bash experiments/inline_parity.sh "$b/check" "$b/model" "$snap" four
node experiments/handoff_check.mjs "$b/check" "$o"
export SMART_DIR="$PWD/$smart" KV_DIR="$PWD/$b/model"
# Cover equal-sized microbatches at different offsets. Fix the draft
# schedule so a timing difference cannot change the number of proposals.
for arm in baseline both; do
    dir="$b/split-$arm"
    mkdir "$dir"
    jq '{zh_report}' results/polyglot/inputs.json > "$dir/prompts.json"
    if [[ $arm == both ]]; then export LAB_DIRECT=1 LAB_TRIM_PENDING=1; fi
    PROMPTS="$dir/prompts.json" SMART_BATCH=128 LAB_HANDOFF_TRACE=1 LAB_KEEP_MTP=1 \
        bash experiments/conversation.sh "$dir" mtp3-smart-q4 1 24
done
node experiments/handoff_stats.mjs "$b" "$o" split
# Two opposite launch orders and reversed prompt order in the second block.
for id in 0 1; do
    arms=(baseline direct trim both)
    if [[ $id == 1 ]]; then arms=(both trim direct baseline); fi
    for arm in "${arms[@]}"; do
        dir="$b/$id-$arm"
        mkdir "$dir"
        jq --arg id "$id" '{en_chat,hi_chat,ja_chat,ko_chat,es_chat,zh_report} |
             if $id=="1" then to_entries|reverse|from_entries else . end' results/polyglot/inputs.json > "$dir/prompts.json"
        unset LAB_DIRECT LAB_TRIM_PENDING
        if [[ $arm == direct || $arm == both ]]; then export LAB_DIRECT=1; fi
        if [[ $arm == trim || $arm == both ]]; then export LAB_TRIM_PENDING=1; fi
        date -u
        echo "$dir"
        PROMPTS="$dir/prompts.json" SMART_BATCH=1024 bash experiments/conversation.sh "$dir" mtp3-smart-q4 1 6
    done
done
node experiments/handoff_stats.mjs "$b" "$o" timing
