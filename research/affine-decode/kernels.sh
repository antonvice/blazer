#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-decode
mkdir -p "$d"
out=$(mktemp -d "$d/air-XXXXXX")
sources=(experiments/affine_decode)
if [[ ${1:-} == probe ]]; then sources+=(research/affine-decode/variants); fi
for src in "${sources[@]}"; do
  name=${src##*/}
  .cache/max/bin/mojo build -I experiments --target-accelerator=apple-m4 --emit air -O3 "$src.mojo" -o "$out/$name.bc"
  for f in "$out"/"${name}_${name}_"*.air; do
    op=${f##*/${name}_${name}_}
    xcrun metallib "$f" -o "$d/${op%%_*}.metallib"
  done
done
