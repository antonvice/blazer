#!/bin/bash
# Compare full vocabulary and recurrent-state hashes before and after decode.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?expected new directory}
probe=$(cd "${2:?probe directory}"; pwd)
join=$(cd "${3:?joined projection directory}"; pwd)
mkdir "$out"
unset LAB_VARIANT DYLD_LIBRARY_PATH
for name in stock native groups4 groups8 joined; do
    libs="$PWD/.cache/native/build/bin"
    groups=2
    case "$name" in
        stock) libs="$PWD/.cache/stock-bin" ;;
        groups*) groups=${name:6:1}; libs="$probe/metal:$libs" ;;
        joined) libs="$join:$libs" ;;
    esac
    env DYLD_LIBRARY_PATH="$libs" LAB_Q4_GROUPS="$groups" LAB_TRACE_JOIN=1 .cache/obj/release-probe \
        .cache/models/Qwen3.5-4B-Q4_K_M.gguf MTL0 256 16 results/m4-study/parity-input.txt "$out/$name.json" 2>"$out/$name.log"
    if [[ $name == joined ]]; then
        [[ $(grep -Eo 'LAB_JOIN layer=[0-9]+' "$out/$name.log" | sort -u | wc -l) -eq 32 ]]
    elif [[ $name == groups* ]]; then
        grep -q "LAB_Q4_GROUPS active n=$groups" "$out/$name.log"
    fi
    jq -e --slurpfile ref "$out/stock.json" 'def check: {input_sha256,ids,prompt_snapshot,final_snapshot}; check==($ref[0]|check)' "$out/$name.json"
done
