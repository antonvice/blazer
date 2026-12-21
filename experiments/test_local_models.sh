#!/bin/bash
# No weights required. Create aliases, dummy backends and spaced paths under a fresh root.
set -euo pipefail
cd "$(dirname "$0")/.."
bin=${QWEN_CLI:-.cache/native/blazer}
if [[ -z ${QWEN_CLI:-} ]]; then
    help=$(./blazer --help)
    [[ $help == Blazer* && $help == *"./blazer run"* && $help == "$(./qwen --help)" ]]
fi
root=$(mktemp -d .cache/test-routes-XXXXXX)
trap 'rm -rf "$root"' EXIT
d=$root/.cache
mkdir -p "$d"/{bench001/{mlx2,mlx4,lm/bin},models,affine-flash,affine-tile} "$root/model directory"
touch "$root/model directory/config.json" "$root/a model.gguf" "$d"/bench001/{mlx2,mlx4}/{config.json,model.safetensors}
touch "$d"/models/Qwen3.5-4B-{Q4_K_M,MTP-BF16}.gguf "$d"/{affine-flash,affine-tile}/worker
touch "$d"/bench001/lm/bin/mlx_lm.{generate,server,chat}
plan(){ "$bin" "$root" "$@" --explain; }
reject(){ if plan "$@" 2>/dev/null; then echo "unexpected success $*" >&2; exit 1; fi; }
plan run --model "$root/a model.gguf" | grep -q 'llama-cli'
plan serve --model "$root/a model.gguf" | grep -q 'llama-server'
plan run --model "$root/model directory" | grep -q 'mlx_lm\.generate$'
plan chat --model "$root/model directory" | grep -q 'mlx_lm\.chat$'
plan serve --model "$root/model directory" | grep -q 'mlx_lm\.server$'
if [[ $(sysctl -n machdep.cpu.brand_string) == "Apple M4" ]]; then
    plan run --model mlx2 | grep -q affine-tile
    plan run --model mlx4 | grep -q affine-flash
else
    plan run --model mlx4 | grep -q mlx_lm.generate
fi
plan run --model mlx2 --tokens 1024 | grep -q mlx_lm.generate
plan serve --model mlx4 | grep -q 'mlx_lm\.server$'
mv "$d/affine-flash/worker" "$d/affine-flash/unavailable"
plan run --model mlx4 | grep -q mlx_lm.generate
reject run --model "$root/missing"
reject run --model "$root"
reject run --model mlx2 --mtp
reject run --model mlx4 --device cpu
reject run --model mlx4 --context 2048
echo "Model routing passed"
