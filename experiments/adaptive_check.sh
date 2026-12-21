#!/bin/bash
# Exercise the installed launcher. The main study separately checks streaming,
# the default cap of three, per-request history reset and vocabulary fallback.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?new output directory}
mkdir "$out"
unset DYLD_LIBRARY_PATH LAB_ADAPTIVE LAB_COST LAB_EARLY LAB_FUSED LLAMA_MTP_DRAFT_VOCAB
reject() {
    local code=0
    ./qwen run hi "$@" >"$out/error" 2>&1 || code=$?
    [[ $code == 2 ]] && grep -Eq 'requires the default 4B|positive and smaller|Choose one draft' "$out/error"
}
policies=(adaptive)
if [[ ${2:-} == cost ]]; then
    policies+=(cost)
    reject --mtp-adaptive --mtp-cost
fi
for name in "${policies[@]}"; do
    reject --mtp-"$name" --device cpu
    reject --mtp-"$name" --mtp-model other.gguf
    reject --mtp-"$name" --draft
    reject --mtp-"$name" --mojo-ffn
    reject --mtp-"$name" --mtp-tokens 0
    reject --mtp-tokens 4 --mtp-"$name"
    reject --mtp-"$name" --context 3
done

prompt="Tell me how rainbows form, in simple words."
for arm in plain fixed "${policies[@]}"; do
    opts=()
    if [[ $arm == adaptive || $arm == cost ]]; then opts=(--mtp-tokens 2 --mtp-"$arm"); fi
    if [[ $arm == fixed ]]; then opts=(--mtp-compact); fi
    LAB_COST_TRACE=1 LAB_POLICY_TRACE=1 ./qwen run "$prompt" --tokens 12 --fresh "${opts[@]+"${opts[@]}"}" \
        >"$out/$arm.txt" 2>"$out/$arm.log"
    test -s "$out/$arm.txt"
    cmp "$out/plain.txt" "$out/$arm.txt"
done
awk '/^LAB_BUDGET /{ if($5<1 || $5>2 || $5>$4) exit 1; n++ }
     END { if(!n) exit 1 }' "$out/adaptive.log"
grep -q 'LAB_CATCHUP rows=2$' "$out/fixed.log"
if grep -Eq '^LAB_(BUDGET|COST) ' "$out/plain.log" "$out/fixed.log"; then exit 1; fi
if [[ ${2:-} == cost ]]; then
    grep '^LAB_COST ' "$out/cost.log" | cut -d' ' -f2- |
        jq -es 'length>0 and all(.[3]>=1 and .[3]<=.[2] and .[2]<=2) and .[0][3]==2'
    LAB_COST_TRACE=1 ./qwen run "$prompt" --tokens 1 --fresh --mtp-cost >"$out/one.txt" 2>"$out/one.log"
    test -s "$out/one.txt"
    if grep -q '^LAB_COST ' "$out/one.log"; then exit 1; fi
fi
echo 'CLI checks passed'
