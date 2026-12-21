#!/bin/bash
# From the project root, after the native, reference and diagnostic builds.
set -euo pipefail
model=.cache/models/Qwen3.5-35B-A3B-Q3_K_M.gguf
out=.cache/moe
mkdir -p "$out"
python3 engine/launch.py Qwen/Qwen3.5-35B-A3B --context 4096 --explain > "$out/plan.json"
cat "$out/plan.json"
prompt=$'<|im_start|>user\nWhy does an ice cube float? Give a short explanation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
for device in gpu cpu; do
    steps=32
    if [[ $device == cpu ]]; then steps=8; fi
    for kind in stock mojo; do
        lib=$PWD/.cache/stock-bin
        set --
        if [[ $kind == mojo ]]; then
            lib=$PWD/.cache/native/build/bin
            set -- "$out/stock-$device/tokens.txt"
        fi
        path=$out/$kind-$device
        log=$path.log
        LAB_VARIANT=$kind LAB_TRACE=1 DYLD_PRINT_LIBRARIES=1 DYLD_LIBRARY_PATH=$lib \
            .cache/obj/probe "$model" "$device" "$prompt" "$steps" "$path" "$@" 2>"$log"
        grep -F -m1 "$lib/libllama." "$log"
        if [[ $kind == mojo ]]; then
            grep -m1 'lab graph: qwen35moe' "$log"
        fi
    done
    for f in tokens.txt logits.f32 state-0.bin "state-$((steps-1)).bin"; do
        test -s "$out/stock-$device/$f"
        cmp "$out/stock-$device/$f" "$out/mojo-$device/$f"
        echo "$device $f identical"
    done
    cat "$out/mojo-$device/text.txt"
    echo
done
