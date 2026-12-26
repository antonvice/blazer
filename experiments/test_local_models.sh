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
# Consume the entire plan so an early match cannot cause SIGPIPE under pipefail.
contains(){ grep "$@" >/dev/null; }
plan(){ "$bin" "$root" "$@" --explain; }
reject(){ if plan "$@" 2>/dev/null; then echo "unexpected success $*" >&2; exit 1; fi; }
plan run --model "$root/a model.gguf" | contains 'llama-cli'
plan serve --model "$root/a model.gguf" | contains 'llama-server'
devices=$("$bin" "$root" devices)
chip=$(sed -n 's/^ *cpu  *//p' <<< "$devices")
if [[ "$chip" == "Apple M"* ]]; then
    plan run --model "$root/model directory" | contains 'mlx_lm\.generate$'
    plan chat --model "$root/model directory" | contains 'mlx_lm\.chat$'
    plan serve --model "$root/model directory" | contains 'mlx_lm\.server$'
    if [[ "$chip" == "Apple M4" ]]; then
        plan run --model mlx2 | contains affine-tile
        plan run --model mlx4 | contains affine-flash
    else
        plan run --model mlx4 | contains mlx_lm.generate
    fi
    plan run --model mlx2 --tokens 1024 | contains mlx_lm.generate
    plan serve --model mlx4 | contains 'mlx_lm\.server$'
    mv "$d/affine-flash/worker" "$d/affine-flash/unavailable"
    plan run --model mlx4 | contains mlx_lm.generate
else
    reject run --model "$root/model directory"
    reject run --model mlx4
fi
reject run --model "$root/missing"
reject run --model "$root"
reject run --model mlx2 --mtp
reject run --model mlx4 --device cpu
reject run --model mlx4 --context 2048
reject run --model mlx4 --auto
reject run --model mlx4 --cache-type-k q8_0
reject run --model mlx4 --ssd-experts
reject run --device CUDA99999
read -r kind id < <(awk '$1=="Default" {print $2,$3}' <<< "$devices")
if [[ $kind == cpu ]]; then
    plan run --device auto | contains -- '-dev, none, -ngl, 0'
else
    plan run --device "$id" | contains -- "-dev, $id,"
    plan run --fit on --cache-type-k q8_0 --cache-type-v q4_0 | contains -- '-ngl, auto, --fit, on, --cache-type-k, q8_0, --cache-type-v, q4_0'
    plan chat --fit off | contains -- '-ngl, 999, --fit, off'
    if [[ $kind == cuda || $kind == rocm ]]; then
        plan chat --device "$kind" | contains -- '-ngl, auto, --fit, on'
        reject serve --memory-mib 4096
        reject chat --ssd-experts
    fi
fi
plan serve --device cpu --cache-type-k q8_0 | contains -- '--no-kv-offload, --cache-type-k, q8_0'
reject run --fit maybe
reject run --moe-cache-mib -1
reject run --expert-batch 65
reject run --expert-batch 0
reject run --expert-batch 512 --moe-cache-cpu-share 0.5
reject run --cache-type-v q4_k
reject run --prefetch-experts 9
reject run --memory-mib 0
reject run --moe-cache-cpu-share 1.1
reject run --cpu-moe --n-cpu-moe 1
reject run --model "$root/a model.gguf" --auto
echo "Model routing passed"
