#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$1; shift
test ! -f "$out.jsonl"
# Record the whole run including pauses between workers.
node research/affine-long/run.mjs "$out.jsonl" "$@" &
job=$!
while kill -0 "$job" 2>/dev/null; do
    gpu=$(ioreg -r -l -d 1 -c AGXAccelerator | sed -n 's/.*"Device Utilization %"=\([0-9]*\).*/\1/p')
    swap=$(vm_stat | awk '/^Swapouts:/{print int($2)}')
    echo "$(date +%s) $(sysctl -n kern.memorystatus_vm_pressure_level) $(sysctl -n vm.loadavg) ${gpu:-NA} $swap" >> "$out-load.log"
    sleep 5
done
wait "$job"
