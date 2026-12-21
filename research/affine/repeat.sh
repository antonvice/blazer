#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
a=research/affine
d=.cache/affine
b=.cache/bench001
test ! -f "$a/repeats.jsonl"
for x in mojo2 mlx2 mlx4 mojo4 mlx2 mojo2 mojo4 mlx4 mojo4 mlx4 mlx2 mojo2 mlx4 mojo4 mojo2 mlx2; do
  case "$x" in
    mlx*) "$b/lm/bin/python" "$a/probe.py" "${x#mlx}" ;;
    mojo*) "$d/probe" "${x#mojo}" ;;
  esac >>"$a/repeats.jsonl"
  echo "$x done"
done
