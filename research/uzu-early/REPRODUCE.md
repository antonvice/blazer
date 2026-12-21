# Repeat the one-layer test

## Verify the archive

Use the workspace root with Node 26, Bash and librsvg. Scoring and plotting use the recorded measurements and need no GPU. The top-level checksum list covers the study and engine sources. The separate binary lists describe the original local cache. Fonts and renderer versions affect PNGs.

```bash
set -euo pipefail
a=research/uzu-early
shasum -a 256 -c "$a/sha256.txt"
node experiments/trellis_isolated_stats.mjs "$a"
node "$a/analyze.mjs"
node "$a/plot.mjs"
```

## Build the two workers

Use a scratch checkout with the [previous setup](../uzu-pulse/REPRODUCE.md#build-in-a-scratch-checkout). Use the same Apple M4, native graph bridge, Mojo 1.2 compiler, packed weights, tokenizer, Apple tools, stock Uzu 0.7.5, instrumented Uzu and OpenAssistant input shards. Start with a clean environment without `LAB_*` overrides and a fresh `.cache/uzu/early` directory. Leave loopback port 18991 free. Stop other inference workers before starting.

```bash
d=.cache/uzu/early
mkdir -p "$d/old"
o=$(mktemp -d research/repeat-early-XXXXXX)
node "$a/inputs.mjs"
cp "$a"/{sources,reference,config}.json "$o/"
cp "$a"/{analyze,plot}.mjs "$o/"
bash experiments/build_trellis.sh --replay
shasum -a 256 -c research/uzu-pulse/libraries.sha256
patch -s -p0 -o "$d/old/trellis.mm" <"$a/base-trellis.mm.patch"
lib="$PWD/.cache/stock-bin"
link_worker() {
    clang++ -Iexperiments -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
        "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
        -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$2"
}
link_worker "$d/old/trellis.mm" "$d/old/qwen-s"
link_worker experiments/trellis.mm "$d/next"
link_worker experiments/trellis_force.mm "$d/replay"
clang -O2 experiments/trellis_memory.c -o "$d/memory"
```

For the measured prior worker we preserved the exact [installed executable](../uzu-pulse/installed.sha256) before building the candidate. If that executable is still available, use it in place of the relinked control. The other two `base-*.patch` files allow reconstruction of the older runner and scorer for source comparisons only. Keep the current runner for both workers.

## Check parity

Allow about 40 GB for the eight Uzu tensor traces. The [digest check](digests.mjs) compares all trace payloads with the previous verified hashes. After replay, the comparison requires no tensor files.

```bash
for t in guitar sphere circuit facts travel ethics; do
 mkdir "$d/$t"; LAB_UZU_FORCE=0 node experiments/trellis_server.mjs "$d/$t" trace "$t"; echo "$t"
done
for t in 1766 1753; do
 mkdir "$d/$t"; limit=128; if [[ $t == 1753 ]]; then limit=512; fi
 LAB_UZU_FORCE=0 LAB_UZU_PROMPT=35 LAB_UZU_LIMIT=$limit node experiments/trellis_server.mjs "$d/$t" trace "$t"; echo "$t"
done
node "$a/digests.mjs"
(
unset LAB_FAST_DECODE LAB_SCAN
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_TILE=1024 LAB_TRELLIS_WORKER="$d/next"
export LAB_SUBMIT_AFTER=1
"$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753} >"$o/parity.jsonl"
cmp "$o/parity.jsonl" research/uzu-pulse/parity.jsonl
wc -l "$o/parity.jsonl"
node experiments/trellis_sessions.mjs >"$o/cache-tests.jsonl"
cmp "$o/cache-tests.jsonl" research/uzu-pulse/cache-tests.jsonl
node experiments/trellis_limits.mjs >"$o/limits.json"
cmp "$o/limits.json" research/uzu-pulse/limits.json

)
node "$a/schedule.mjs" check >"$o/edges.jsonl"
```

## Measure

The [runner](../../experiments/trellis_isolated.mjs) uses one live process at a time, including the stock server. Run each command to completion, then start the next. Do not add a second worker to prepare the development runs. The new study directory receives all timing logs and graphs.

```bash
node experiments/trellis_isolated.mjs "$o"
node experiments/trellis_isolated_stats.mjs "$o"
node "$a/schedule.mjs" >"$o/schedule.jsonl"
node "$o/analyze.mjs"
node "$o/plot.mjs"
```

The [protocol](protocol.md) records selection and decision rules. A repeat on these prompts measures reproducibility. A subsequent fresh comparison will need new inputs.
