#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=.cache/affine-flash
a=research/affine-flash
s=.cache/affine-smart
lib="$PWD/.cache/stock-bin"
mkdir -p "$d"
if [[ $# == 0 ]]; then
  bash research/affine-long/build.sh
  bash "$a/kernels.sh"
fi
bin=${1:-worker}; src="$a/$bin.mm"
set --
case "$bin" in
  chunks)
    # The batch study uses a single resident worker and a fixed 2K document.
    src="$d/chunks.mm"
    sed -e 's/B=128,CTX/B=512,CTX/' -e 's/const bool panels=/bool panels=/' \
        -e '/if(dir&&!cli&&(req.size()/i\
                int chunk=req.at("chunk"); req.erase("chunk");\
                run.panels=chunk<0; chunk=abs(chunk);\
                if(chunk!=128&&chunk!=512)throw std::runtime_error("invalid chunk");
' -e 's/int batch=run.control?64:B/int batch=chunk/' \
        -e 's/n<=0||n+cap/n<=0||n>2048||n+cap/' "$d/worker.mm" > "$src"
    sed 's/ids, max_tokens=/ids, prefill_step_size=req["chunk"], max_tokens=/' research/v0.01/mlx_worker.py > "$d/chunks.py" ;;
  panel|bench)
    # Only construct the buffers used by the microbenchmarks.
    sed 's/    Run(const Tape/    Run()=default; Run(const Tape/' .cache/affine-long/worker.mm > "$d/probe.mm" ;;
  worker|check|lean)
    patch -s -o "$d/worker.mm" .cache/affine-long/worker.mm <"$a/worker.patch"
    src="$d/worker.mm"
    if [[ $bin != worker ]]; then
      src="$d/check.mm"
      patch -s -o "$src" research/affine-long/check.mm <"$a/check.patch"
      if [[ $bin == lean ]]; then set -- -DLAB_LEAN; fi
    fi ;;
  *) exit 2 ;;
esac
clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc "$@" -Iexperiments -I"$a" -I"$d" -I.cache/affine-long -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
  "$src" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o "$s/smart_mtp.o" "$s/affine_policy.o" \
  -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$d/$bin"
