#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine
a=research/affine
b=.cache/bench001
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test ! -f "$a/kernels.jsonl"
for x in mlx2 mojo2 mojo4 mlx4 mlx4 mojo4 mojo2 mlx2; do
  case "$x" in
    mlx*) "$b/lm/bin/python" "$a/probe.py" "${x#mlx}" ;;
    mojo*) "$d/probe" "${x#mojo}" ;;
  esac >>"$a/kernels.jsonl"
  echo "$x done"
done
node <<'JS'
const fs=require('fs'),s=require('./research/uzu-early/sources.json')
const t=require('./.cache/uzu/early/'+s.sha256+'.json')
let file='',input=''
for(let {index,cap} of s.list)if(cap===128){
 const prompt='<|im_start|>user\n'+t[index]+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 file+=JSON.stringify({index,prompt})+'\n'
 input+=JSON.stringify({prompt,limit:1})+'\n'
}
fs.writeFileSync('.cache/affine/inputs',file)
fs.writeFileSync('.cache/affine/prefill',input)
JS
for bits in 2 4; do
  : > "$d/logits$bits"
  LAB_MLX="$b/mlx$bits" LAB_FIRST_LOGITS="$d/logits$bits" "$d/worker" <"$d/prefill" >"$d/first$bits.jsonl"
  "$b/lm/bin/python" "$a/verify.py" "$bits" > "$a/verify$bits.jsonl"
  head -3 "$a/verify$bits.jsonl"
done
