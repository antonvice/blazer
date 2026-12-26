#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mock() {
    printf '#!/bin/sh\necho "%s"\n' "$2" > "$tmp/$1"
    chmod +x "$tmp/$1"
}
detect() { PATH="$tmp:/usr/bin:/bin" sh engine/backend.sh; }
unset GGML_CUDA GGML_HIP BLAZER_BACKEND
mock uname Linux
mock nvidia-smi unavailable
mock rocminfo unavailable
[ "$(detect)" = cpu ]
mock hipcc hipcc
mock rocminfo '  Name:                    gfx1100'
[ "$(detect)" = rocm ]
mock nvcc nvcc
mock nvidia-smi 'GPU 0: Test device'
[ "$(detect)" = cuda ]
[ "$(BLAZER_BACKEND=cpu detect)" = cpu ]
[ "$(GGML_CUDA=OFF detect)" = rocm ]
[ "$(GGML_HIP=ON detect)" = rocm ]
if (GGML_HIP=ON GGML_CUDA=ON detect) 2>/dev/null; then exit 1; fi
printf '%s\n' '#!/bin/sh' 'case "$1" in -s) echo Darwin;; -m) echo arm64;; esac' > "$tmp/uname"
[ "$(detect)" = metal ]
echo 'Build selection passed'
