#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?new directory}
mkdir "$d"
unset LAB_SOLO LAB_SMART DYLD_LIBRARY_PATH
export LAB_STEP_TRACE=1
prompt='How can I make a small balcony feel like a garden?'
for arm in plain qkv smart both; do
    args=()
    if [[ $arm == smart || $arm == both ]]; then args+=(--mtp-smart); fi
    if [[ $arm == qkv || $arm == both ]]; then args+=(--mojo-qkv); fi
    ./qwen run --fresh --tokens 24 "${args[@]+"${args[@]}"}" "$prompt" > "$d/$arm.txt" 2> "$d/$arm.log"
    test -s "$d/$arm.txt"
    count=$(grep -c 'STEP_HIT 7$' "$d/$arm.log" || true)
    printf '%s launches %d\n' "$arm" "$count"
    if [[ $arm == qkv || $arm == both ]]; then
        [[ $count -gt 0 ]]
        if grep STEP_HIT "$d/$arm.log" | grep -v 'STEP_HIT 7$'; then exit 1; fi
    else
        [[ $count == 0 ]]
    fi
    cmp "$d/plain.txt" "$d/$arm.txt"
done
shasum -a 256 "$d"/*.txt
