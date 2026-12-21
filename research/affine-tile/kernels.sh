#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-tile
mkdir -p "$d"
out=$(mktemp -d "$d/air-XXXXXX")
for src in experiments/affine experiments/affine_tile research/affine-tile/variants; do
    name=${src##*/}
    .cache/max/bin/mojo build -I experiments --target-accelerator=apple-m4 --emit air -O3 "$src.mojo" -o "$out/$name.bc"
    for f in "$out"/"${name}_${name}_"*.air; do
        op=${f##*/${name}_${name}_}
        xcrun metallib "$f" -o "$d/${op%%_*}.metallib"
    done
done
