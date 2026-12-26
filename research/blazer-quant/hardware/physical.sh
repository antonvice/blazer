#!/bin/sh
# Run on the host under test with the pinned Q4_K_M already installed.
set -eu
cd "$(dirname "$0")/../../.."
case "${1:-}" in
    metal) prefix=MTL;;
    cuda) prefix=CUDA;;
    rocm) prefix=ROCm;;
    *) echo 'Expected metal, cuda or rocm' >&2; exit 2;;
esac
d=$(mktemp -d .cache/native/offload-XXXXXX)
echo "Local log directory $d"
./blazer devices > "$d/devices"
cat "$d/devices"
awk -v kind="$1" '$1=="Default" && $2==kind {ok=1} END {exit !ok}' "$d/devices" || {
    echo "Default GPU is not $1" >&2; exit 1;
}
LLAMA_ARG_LOG_VERBOSITY=4 ./blazer run "Return just the number. What is 17 plus 26?" \
    --device auto --tokens 12 --stats > "$d/answer" 2> "$d/log"
id=$(awk '$1=="Default" {print $3}' "$d/devices")
case "$id" in "$prefix"[0-9]*) ;; *) exit 1;; esac
grep -F "using device $id " "$d/log"
grep -E 'offloaded [1-9][0-9]*/[0-9]+ layers to GPU' "$d/log"
grep 'First text' "$d/log"
[ "$(cat "$d/answer")" = 43 ] || { echo 'Unexpected answer' >&2; exit 1; }
echo 'Correct answer 43'
