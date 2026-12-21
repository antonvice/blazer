#!/bin/bash
# One model resident at a time. Repeat native BF16 to check drift across MAX.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?use a fresh output directory}
cap=${2:-32}
if [[ ${3:-} == --reverse ]]; then
    # This block follows the first run, without other builds in progress.
    for arm in max-serial-bf16 max-bf16; do
        dest="$out/$arm-repeat"
        mkdir "$dest"
        cp "$out/stock-bf16/prompts.json" "$dest/"
        echo "$(date -u) $arm-repeat"
        sysctl vm.swapusage
        bash experiments/conversation.sh "$dest" "$arm" 1 "$cap"
    done
    exit 0
fi
mkdir "$out"
for arm in stock-bf16 native-bf16 max-bf16 max-serial-bf16 native-bf16; do
    dest="$out/$arm"
    if [[ -d "$dest" ]]; then dest="$dest-repeat"; fi
    mkdir "$dest"
    if [[ $arm != stock-bf16 ]]; then cp "$out/stock-bf16/prompts.json" "$dest/"; fi
    echo "$(date -u) $arm"
    sysctl vm.swapusage
    bash experiments/conversation.sh "$dest" "$arm" 1 "$cap"
done
