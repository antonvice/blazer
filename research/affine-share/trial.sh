#!/bin/bash
# One measured process at a time, with system-wide samples every five seconds.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$1
shift
test ! -e "$out.jsonl"
lock=.cache/affine-long/running
( set -o noclobber; : > "$lock" )
trap 'unlink "$lock"' EXIT
sample(){
    gpu=$(ioreg -r -l -d 1 -c AGXAccelerator | sed -n 's/.*"Device Utilization %"=\([0-9]*\).*/\1/p')
    echo "$(date +%s) $(sysctl -n kern.memorystatus_vm_pressure_level) ${gpu:-NA} $(vm_stat | awk '/^Swapouts:/{print int($2)}')" >> "$out-load.log"
}
sample
/usr/bin/time -l "$@" > "$out.jsonl" 2> "$out.log" &
job=$!
while kill -0 "$job" 2>/dev/null; do sleep 5; sample; done
wait "$job" || { tail -32 "$out.log"; exit 1; }
tail -1 "$out.log"
