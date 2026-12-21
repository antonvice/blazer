#!/bin/bash
# Offline conversion of the two pinned, original Qwen3.5-4B shards.
set -euo pipefail
cd "$(dirname "$0")/.."
full=0
small=0
for flag in "$@"; do
    case "$flag" in
        --full) full=1 ;;
        --small-head) small=1 ;;
        *) echo "usage: bash experiments/prepare_4b.sh [--full] [--small-head]" >&2; exit 2 ;;
    esac
done
src=.cache/models/max-Qwen3.5-4B
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$src"
shasum -a 256 -c - <<'HASHES'
26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61  model.safetensors-00001-of-00002.safetensors
cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188  model.safetensors-00002-of-00002.safetensors
HASHES
cd ../../..
convert() {
    local dest=$1
    shift
    if [[ -f "$dest" ]]; then
        echo "Keeping existing $dest"
        return
    fi
    "${CONVERTER_PYTHON:-python3}" -B .cache/native/llama-src/convert_hf_to_gguf.py \
        "$src" --outtype bf16 "$@" --outfile "$dest.partial"
    mv "$dest.partial" "$dest"
}
base=.cache/models/Qwen3.5-4B
convert "$base-MTP-BF16.gguf" --mtp
if ((full)); then convert "$base-BF16.gguf"; fi
if ((small)) && [[ ! -f $base-MTP-Q4_K_M.gguf ]]; then
    cmake --build .cache/stock-build --target llama-quantize -j 2
    .cache/stock-build/bin/llama-quantize "$base-MTP-BF16.gguf" "$base-MTP-Q4_K_M.gguf.partial" Q4_K_M 2
    mv "$base-MTP-Q4_K_M.gguf.partial" "$base-MTP-Q4_K_M.gguf"
fi
