#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-flash
mkdir -p "$d"
out=$(mktemp -d "$d/air-XXXXXX")
if [[ $# == 0 ]]; then set -- affine_flash affine_panel; fi
for unit in "$@"; do
  .cache/max/bin/mojo build -I experiments --target-accelerator=apple-m4 --emit air -O3 "experiments/$unit.mojo" -o "$out/k.bc"
  for f in "$out"/k_${unit}_*.air; do
    op=${f##*/k_${unit}_}
    xcrun metallib "$f" -o "$d/${op%%_*}.metallib"
  done
done
