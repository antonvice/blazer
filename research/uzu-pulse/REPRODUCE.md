# Repeat the M4 tests

## Check archived results

Run from the workspace root with Node 26, Bash and librsvg. The first check covers the recorded inputs, sources, logs and figures. Statistics are deterministic. A different font stack can change PNG rendering.

```bash
set -euo pipefail
a=research/uzu-pulse
shasum -a 256 -c "$a/sha256.txt"
for t in sweep sweep2 sweep3; do node "$a/sweep.mjs" "$t"; done
for t in screen combine; do node "$a/calibrate.mjs" "$t"; done
node experiments/trellis_isolated_stats.mjs "$a"
node "$a/analyze.mjs"
node "$a/plot.mjs"
```

## Build in a scratch checkout

Use the [existing data and toolchain setup](../uzu-lanes/REPRODUCE.md#scratch-build). The tests need the M4, the native graph bridge, the pinned Qwen tokenizer and Mirai conversion, the Mojo 1.2 GPU toolchain, Apple Metal compiler, stock Uzu and a separate instrumented Uzu. The [earlier input setup](../uzu-decode/REPRODUCE.md#build-in-a-scratch-checkout) describes the first 2,000 OpenAssistant rows under `.cache/uzu/decode/inputs`. The [manifest](sources.json) contains IDs and hashes. The prompt text stays in the local cache.

Use an empty `.cache/uzu/pulse` in the scratch checkout. Start with no LAB variables. The original timed baseline is the previously installed executable. The reverse patches allow rebuilding the source used for the control in a scratch environment. The [binary hashes](binaries.sha256) identify the exact timed artifacts.

```bash
d=.cache/uzu/pulse
mkdir -p "$d/old" "$d/test"
o=$(mktemp -d .cache/uzu/repeat-pulse-XXXXXX)
cp "$a"/{sources,reference,config}.json "$o/"
node "$a/inputs.mjs"
bash experiments/build_trellis.sh --replay
shasum -a 256 -c "$a/libraries.sha256"
cp .cache/uzu/qwen-s "$d/next"
cp .cache/uzu/force/replay "$d/replay"
clang -O2 experiments/trellis_memory.c -o "$d/memory"
for f in trellis.mm qtip.mojo trellis_rows.mojo; do
    patch -s -p0 -o "$d/old/$f" <"$a/base-$f.patch"
done
lib="$PWD/.cache/stock-bin"
link_worker() {
    clang++ -Iexperiments -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
        "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
        -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$2"
}
link_worker "$d/old/trellis.mm" "$d/old/qwen-s"
```

For a check of the earlier study's source manifest, apply the six `base-*.patch` files in a separate scratch tree. They restore the earlier Mojo, host, build and measurement sources. Do not apply them to the candidate tree.

## Reference replay and measurements

Use the [eight trace commands](../uzu-decode/REPRODUCE.md#check-the-arithmetic) with `d=.cache/uzu/pulse` through both capture loops. Allow about 40 GB for the tensors. Use the pinned instrumented Uzu source build only for this capture. Run the benchmark with the vendor binary. Loopback port 18991 must be free. The runner waits for each model process to exit before loading another. Use a new output directory for every trial.

```bash
node "$a/digests.mjs"
(
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_TILE=1024
export LAB_FAST_DECODE=1 LAB_TRELLIS_WORKER="$d/next"
"$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753} >"$o/parity.jsonl"
cmp "$a/parity.jsonl" "$o/parity.jsonl"
node experiments/trellis_sessions.mjs >"$o/cache-tests.jsonl"
node experiments/trellis_limits.mjs >"$o/limits.json"
for arm in prior lab; do
    worker="$d/next"
    if [[ "$arm" == prior ]]; then worker="$d/old/qwen-s"; fi
    LAB_STEP_TIMES=1 LAB_STAGES=1 LAB_TRELLIS_WORKER="$worker" node "$a/screen.mjs" 0 1 24 >"$o/$arm.jsonl" 2>"$o/$arm.log"
done
)
node experiments/trellis_isolated.mjs "$o"
node experiments/trellis_isolated_stats.mjs "$o"
```

## Calibration only

The following commands rebuild the selection kernels and test worker from the control code. Use the same variables and helper function as above. These variants are separate from the final executable and never run on the fresh questions.

```bash
link_worker "$a/sweep.mm" "$d/sweep"
build_variants() {
    node "$a/generate.mjs" "$d" "$@"
    local air
    air=$(mktemp -d "$d/test/build-XXXXXX")
    .cache/max/bin/mojo build -O3 --target-accelerator=apple-m4 --emit air "$d/test/pulse.mojo" -o "$air/code.bc"
    for k in "$air"/code_pulse_*air; do
        op=${k##*code_pulse_}
        xcrun metallib "$k" -o "$d/test/${op%%_*}.metallib"
    done
}
build_variants read dot vec fixed pair readdot
"$d/sweep" "$d/test" 14 base read dot vec fixed pair readdot base-64 base-128 base-256 base-32 >"$o/sweep.jsonl"
build_variants stride bits half fma sum fixeddot vecdot stridefixed
"$d/sweep" "$d/test" 18 base stride bits half fma sum fixeddot vecdot stridefixed dot fixed >"$o/sweep2.jsonl"
"$d/sweep" "$d/test" 24 base half half-64 stridefixed stridefixed-64 bits bits-64 vecdot-128 fixed-64 base-64 base-128 >"$o/sweep3.jsonl"
.cache/max/bin/mojo build -O3 -I experiments --target-accelerator=apple-m4 --emit air "$a/join.mojo" -o "$d/test/j.bc"
for k in "$d"/test/j_join_*air; do
    op=${k##*j_join_}
    xcrun metallib "$k" -o "$d/test/${op%%_*}.metallib"
done
patch -s -p0 -o "$d/test/trellis.mm" "$d/old/trellis.mm" <"$a/probe.patch"
link_worker "$d/test/trellis.mm" "$d/probe"
(
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_TILE=1024
export LAB_TRELLIS_WORKER="$d/probe"
node "$a/screen.mjs" 0,1,2,262,8,16,32,512,807,822 2 16 >"$o/screen.jsonl"
node "$a/screen.mjs" 0,546,806,550,98 2 24 >"$o/combine.jsonl"
)
```

## Dispatch diagnostic

Use the final source and the same packed kernels as the candidate. This follow-up uses only the six development questions.

```bash
patch -s -p0 -o "$d/cut.mm" <"$a/cut.patch"
link_worker "$d/cut.mm" "$d/cut"
(
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_TILE=1024
export LAB_FAST_DECODE=1 LAB_STEP_TIMES=1 LAB_TRELLIS_WORKER="$d/cut"
node "$a/screen.mjs" 0,1,2,3,4 1 32 >"$o/cut.jsonl" 2>"$o/cut.log"
node "$a/screen.mjs" 4,3,2,1,0 1 32 >"$o/reverse.jsonl" 2>"$o/reverse.log"
)
```

The statistical scripts resolve files beside themselves. Copy the analysis scripts into a separate study directory under `research/` with the replacement logs and manifests to render a repeat without overwriting the archived outputs.
