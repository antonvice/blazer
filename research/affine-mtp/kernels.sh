#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-mtp
mkdir -p "$d"
out=$(mktemp -d "$d/air-XXXXXX")
.cache/max/bin/mojo build -I experiments --target-accelerator=apple-m4 --emit air -O3 experiments/affine_mtp.mojo -o "$out/k.bc"
for f in "$out"/k_affine_mtp_*.air; do
  op=${f##*/k_affine_mtp_}
  xcrun metallib "$f" -o "$d/${op%%_*}.metallib"
done
