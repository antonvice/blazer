#!/bin/sh
# Identify the same device as the runtime. Always collect a fresh profile on this host.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
devices=$("$root/blazer" devices)
id=$(printf '%s\n' "$devices" | awk '$1=="Default" {print $3}')
[ -n "$id" ] || { echo 'No GPU registered by this build' >&2; exit 1; }
chip=$(printf '%s\n' "$devices" | awk -F ' · ' -v id="$id" '$1 ~ ("^ *" id " *$") {gsub(/^ +| +$/, "", $2); print $2}')
[ -n "$chip" ] || { echo 'Missing GPU description' >&2; exit 1; }
d=$4
"$root/.cache/quant/profile" "$id" "$1" "$2" > "$d/profile.json"
node "$root/research/blazer-quant/hardware/select.mjs" "$2" "$3" "$d/profile.json" "$chip" "$d/selection.json" > "$d/types.txt"
echo "Measured $chip decode kernels. Selection saved to $d/selection.json" >&2
