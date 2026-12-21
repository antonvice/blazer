#!/bin/bash
# Compile the actual ggml graph probe and assert which shape used Mojo.
set -euo pipefail
cd "$(dirname "$0")/.."
lib=$(cd "${1:?library directory}" && pwd)
capture=${2:?two-position tensor capture}
which_case=${3:-2}
[[ $which_case == 0 || $which_case == 2 ]] || exit 2
clang++ -O3 -std=c++17 -I.cache/llama-src/ggml/include experiments/inline_check.cpp \
    -L.cache/native/build/bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/native/build/bin" -o "$lib/check"
DYLD_LIBRARY_PATH="$lib" "$lib/check" "$capture" > "$lib/check.txt" 2>"$lib/check.log"
awk -v expected="$which_case" '
    /LAB_CASE/ { test = $2; cases++ }
    /LAB_AIR dispatch/ { if (test != expected) exit 1; calls++ }
    END { if (cases != 3 || calls != 1) exit 1 }
' "$lib/check.log"
cat "$lib/check.txt"
grep -E 'LAB_CASE|LAB_AIR' "$lib/check.log"
