#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-long
mkdir -p "$d"
out=$(mktemp -d "$d/air-XXXXXX")
.cache/max/bin/mojo build -I experiments --target-accelerator=apple-m4 --emit air -O3 experiments/affine_long.mojo -o "$out/k.bc"
for f in "$out"/k_affine_long_*.air; do
  op=${f##*/k_affine_long_}
  xcrun metallib "$f" -o "$d/${op%%_*}.metallib"
done
xcrun -sdk macosx metal -fmodules-cache-path=.cache/uzu/modules -std=metal4.0 -o "$d/long.metallib" experiments/affine_long.metal
