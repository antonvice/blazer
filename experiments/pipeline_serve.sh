#!/bin/bash
# Experimental local Qwen3.5-4B profile. No changes to ./qwen or installed libraries.
set -eu
cd "$(dirname "$0")/.."
dir=$(cd "${1:?expected the combined pipeline build}" && pwd)
port=${2:-18985}
for file in libggml-base.1.dylib libggml-metal.1.dylib libllama-common.1.dylib libllama-server-impl.dylib; do
    test -s "$dir/$file" || { echo "missing $dir/$file" >&2; exit 1; }
done
unset LAB_MTP_EXT LAB_VARIANT LAB_MOJO_DRAFT LAB_BOUNDED
export DYLD_LIBRARY_PATH="$dir" LAB_PIPE=1
exec .cache/native/build/bin/llama-server -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf \
    --offline --no-ui --host 127.0.0.1 --port "$port" --alias qwen4b \
    -dev MTL0 -ngl 999 -ot token_embd.weight=MTL0 -t 4 -tb 4 -c 4096 -np 1 -fa on \
    --no-cache-prompt --no-warmup --reasoning off
