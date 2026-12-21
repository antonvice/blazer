#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-decode
mkdir -p "$d"
node - <<'JS' >"$d/jobs"
const {sha256}=require('./research/uzu-early/sources.json')
const chats=require('./.cache/uzu/early/'+sha256+'.json')
for(let i of [837,169,54]){
  const prompt='<|im_start|>user\n'+chats[i]+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
  console.log(JSON.stringify({prompt,limit:33}))
}
JS
for mode in STAGES STEP_TIMES; do
  env LAB_MLX=.cache/bench001/mlx4 LAB_${mode}=1 .cache/affine-tile/worker <"$d/jobs" >"$d/$mode.out" 2>"$d/$mode.log"
done
grep '^{' "$d/STAGES.log" >"$d/stages.jsonl"
grep '^{' "$d/STEP_TIMES.log" >"$d/steps.jsonl"
