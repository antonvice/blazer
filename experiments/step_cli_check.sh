#!/bin/bash
# Check the new launcher before installing it in the local build cache.
set -euo pipefail
cd "$(dirname "$0")/.."
exe=${1:?compiled launcher}
"$exe" "$PWD" --help | grep -- '--mojo-qkv'
reject(){
  local rc=0 msg
  msg=$("$exe" "$PWD" run --mojo-qkv --tokens 1 hello "$@" 2>&1) || rc=$?
  if [[ $rc == 0 || $msg != *"--mojo-qkv requires"* ]]; then echo "$msg"; exit 1; fi
  echo "Correctly rejected $*"
}
reject --device cpu
reject --model other.gguf
reject --draft
reject --stock-lookup
reject --mojo-ffn
reject --mtp
reject --mtp-compact
reject --mtp-adaptive
reject --mtp-cost
