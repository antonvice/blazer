#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
a=research/affine-smart
out=${1:-.cache/affine-smart}
node "$a/load.mjs" >> "$out/load.jsonl" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
node "$a/run.mjs" "$out/chats.jsonl" "${2:-}" >> "$out/progress.log" 2>&1 || { tail -18 "$out/progress.log"; exit 1; }
tail -10 "$out/progress.log"
