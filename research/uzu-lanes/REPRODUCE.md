# Reproducing the M4 runs

## Offline checks

From the workspace root, use Bash, Node 26 and librsvg. The scripts fail if reference state, held-out prompt IDs, launch order, response counts or worker tokens disagree. The archive includes original timing files. Local rendering may vary by font.

```bash
a=research/uzu-lanes
shasum -a 256 -c "$a/sha256.txt"
node "$a/analyze.mjs"
node experiments/trellis_isolated_stats.mjs "$a"
node "$a/plot.mjs"
```

## Scratch build

Start in a scratch checkout with no LAB variables. Use the [prerequisites and data setup](../uzu-prompt/REPRODUCE.md#build-and-check-the-cli) through the OpenAssistant input setup. The [pinned stock build](../uzu/REPRODUCE.md) must be available at `.cache/uzu/0.7.5/mirai-aarch64-apple-darwin`. The scratch run expects the existing converted 4B-S weights, tokenizer, graph bridge, compiler and the local train rows in `.cache/uzu/decode/inputs`. The input checker verifies the 30 prompts by both message ID and trimmed text hash against prior manifests.

```bash
set -euo pipefail
a=research/uzu-lanes
d=.cache/uzu/lanes
mkdir -p "$d/old"
o=$(mktemp -d .cache/uzu/repeat-lanes-XXXXXX)
cp "$a"/{config,sources,reference}.json "$o/"
node "$a/inputs.mjs"
bash experiments/build_trellis.sh --replay
cp .cache/uzu/qwen-s "$d/next"
cp .cache/uzu/force/replay "$d/replay"
cp .cache/uzu/air/packed.metallib "$d/"
clang -O2 experiments/trellis_memory.c -o "$d/memory"
patch -s -p0 -o "$d/old/trellis.mm" < "$a/prior.patch"
patch -s -p0 -o "$d/old/trellis_prefix.h" < "$a/prior-cache.patch"
patch -s -p0 -o "$d/old/trellis.metal" < "$a/prior-metal.patch"
xcrun -sdk macosx metal -Iexperiments -fmodules-cache-path=.cache/uzu/modules -std=metal4.0 \
  -DLAB_PACKED_ROTATION=1 -o "$d/old/packed.metallib" "$d/old/trellis.metal"
lib="$PWD/.cache/stock-bin"
link_worker() {
    clang++ -Iexperiments -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
        "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
        -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$2"
}
link_worker "$d/old/trellis.mm" "$d/old/qwen-s"
```

The old worker in the timed trial was the previously installed executable. The reverse patches rebuild its source for a repeat. The [manifest](binaries.sha256) identifies the actual timed files.

## Force and measure

Use the eight instrumented Uzu captures described in [the earlier replay procedure](../uzu-decode/REPRODUCE.md#check-the-arithmetic) with `d=.cache/uzu/lanes`. Allow about 40 GB for temporary tensors. The [hashes](trace-hashes.json) identify the original captures. The replay consumes the actual reference IDs even if local argmax were to differ.

```bash
(
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_TILE=1024
export LAB_TRELLIS_WORKER="$d/next" LAB_SCAN=1 LAB_STATE="$d/packed.metallib"
"$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753} >"$o/parity.jsonl"
cmp "$a/parity.jsonl" "$o/parity.jsonl"
node experiments/trellis_sessions.mjs >"$o/cache-tests.jsonl"
node experiments/trellis_limits.mjs >"$o/limits.json"
env -u LAB_SCAN node experiments/trellis_sessions.mjs >"$o/dual-session.jsonl"
prior_chat() {
    env -u LAB_SCAN LAB_TRELLIS_WORKER="$d/old/qwen-s" LAB_STATE="$d/old/packed.metallib" node "$a/threads.mjs" prior "$1"
}
compare_threads() {
    prior_chat 0
    node "$a/threads.mjs" lab 0
    node "$a/threads.mjs" lab 1
    prior_chat 1
}
compare_threads >"$o/threads.jsonl"
node experiments/trellis_isolated.mjs "$o"
unset LAB_SCAN
compare_threads >"$o/cache-only.jsonl"
)
node experiments/trellis_isolated_stats.mjs "$o"
```

Use a fresh output directory. The HTTP runner appends raw data and requires loopback port 18991 for the stock server. Keep other engines closed. It waits for each process to exit before launching the next. Diagnostic runs with extra encoders stay separate.

## Candidate archive

To repeat the diagnostic profile and the standard reduction check before discarding the Uzu traces, use the following commands. The latter requires Homebrew LLVM.

```bash
(
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_TILE=1024 LAB_SCAN=1
export LAB_TRELLIS_WORKER="$d/next" LAB_STATE="$d/packed.metallib"
node "$a/screen.mjs" '{"chosen":{}}' 1 32 >"$o/untimed-stages.jsonl"
LAB_STAGES=1 node "$a/screen.mjs" '{"chosen":{}}' 1 32 >"$o/stages.jsonl" 2>"$o/stages.log"
env -u LAB_SCAN -u LAB_STATE -u LAB_TRELLIS_WORKER node "$a/screen.mjs" '{"installed":{}}' 1 32 >"$o/installed-screen.jsonl"
bash "$a/reduction.sh" >"$o/reduction.log"
)
```

The first calibration worker uses [early-worker.patch](early-worker.patch), [early-metal.patch](early-metal.patch), [early-scan.patch](early-scan.patch), [prior-cache.patch](prior-cache.patch) and [layout.patch](layout.patch). The layout source emits swizzled or transposed tiles with `-DLAYERED=1` and either `-DSWIZZLE=1` or `-DTRANSPOSE=1`. The wider harness uses [wide-worker.patch](wide-worker.patch). The [vector version](vector.patch) moves the BF16 cast into the [following gate](vector-metal.patch). Patches are independent diffs against the final files. They are not required for the current CLI.

The [screen](screen.mjs) takes a JSON arm map, pass count and output cap. The early worker uses layout 0, 1 and 2 for standard, swizzle and transpose respectively. Recurrence 0 is the original, 1 is Metal and 2 is two-row Mojo. In the wider harness 2–5 select one, two, four and eight rows respectively. Set `LAB_STAGES=1` only for GPU profiling, saving stderr next to stdout. The production worker has no runtime row-count sweep.
