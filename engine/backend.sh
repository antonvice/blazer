#!/bin/sh
# Select one native ggml build. Runtime visibility is checked separately.
set -eu
backend=${BLAZER_BACKEND:-auto}
if [ "$backend" = auto ]; then
    case "${GGML_CUDA:-OFF}:${GGML_HIP:-OFF}" in
        ON:ON) echo "Select one of CUDA or HIP per build." >&2; exit 2;;
        ON:*) backend=cuda;;
        *:ON) backend=rocm;;
    esac
fi
if [ "$backend" = auto ]; then
    if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then
        backend=metal
    elif [ "${GGML_CUDA:-ON}" = ON ] && command -v nvcc >/dev/null && nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then
        backend=cuda
    elif [ "${GGML_HIP:-ON}" = ON ] && command -v hipcc >/dev/null && rocminfo 2>/dev/null | grep -Eq 'Name: +gfx[0-9]'; then
        backend=rocm
    else
        backend=cpu
    fi
fi
case "$backend" in
    metal|cuda|rocm|cpu) echo "$backend";;
    *) echo "Expected BLAZER_BACKEND=auto, metal, cuda, rocm or cpu" >&2; exit 2;;
esac
