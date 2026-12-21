#!/bin/bash
# Repeat the contested 32K result and compare old/new Mojo at 2K in
# both orders. "stock" completes the second stock pass, longest first.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:?provide an output directory}
case ${2:-repeat} in
    repeat) jobs=(mlx/32768 control/2048 mojo/2048 mojo/2048 control/2048);;
    stock) jobs=(mlx/65536 mlx/16384 mlx/8192 mlx/4096 mlx/2048 mlx/1024 mlx/512 mlx/128);;
    *) exit 2;;
esac
file="$out/${2:-repeat}"
test ! -f "$file.jsonl"
node research/affine-long/run.mjs "$file.jsonl" "${jobs[@]}" &
job=$!
while kill -0 "$job" 2>/dev/null; do
    echo "$(date +%s) $(sysctl -n kern.memorystatus_vm_pressure_level) $(sysctl -n vm.loadavg)" >> "$file-load.log"
    sleep 10
done
wait "$job"
