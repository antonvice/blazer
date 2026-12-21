#!/bin/bash
# Extra diagnostic binary. Toggle kernels per request without reloading weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-decode
lib="$PWD/.cache/stock-bin"
sed '/if(dir\&\&!cli\&\&(req.size()/i\
                run.packed4=run.overlap=req.at("candidate").get<bool>();req.erase("candidate");
' "$d/worker.mm" >"$d/pair.mm"
grep -q 'req.at("candidate")' "$d/pair.mm"
clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Iexperiments -I"$d" -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$d/pair.mm" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/pair"
