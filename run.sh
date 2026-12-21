#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p results
export LC_ALL=C
stamp=$(date -u +%Y%m%dT%H%M%SZ)
arch=$(uname -m)
cc=${CC:-cc}
{
  date -u
  uname -sm
  "$cc" --version
  if [ "$(uname -s)" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string
    sysctl vm.swapusage
    if [ -n "${GGML_CPU_LIB:-}" ]; then
      printf 'ggml library: %s\n' "$GGML_CPU_LIB"
      shasum -a 256 "$GGML_CPU_LIB"
    fi
  fi
} > "results/$stamp-host.txt"
case "$arch" in
 arm64|aarch64) "$cc" -O3 -std=c11 -march=armv8.2-a+dotprod bench.c dot2.S -lm -ldl -o results/bench ;;
 *) "$cc" -O3 -std=c11 bench.c -lm -o results/bench ;;
esac
# No tee pipeline: preserve failure exit status and never present partial CSV as success.
results/bench > "results/$stamp.csv.tmp"
mv "results/$stamp.csv.tmp" "results/$stamp.csv"
cat "results/$stamp.csv"
