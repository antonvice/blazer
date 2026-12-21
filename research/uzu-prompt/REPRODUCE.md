# Reproduce the prompt study

Use Bash in the project root. The offline report requires Node 26 and librsvg. The timing tests need a scratch checkout on the M4 and the [pinned Uzu and model setup](../uzu/REPRODUCE.md). Keep the original evidence in this folder. A repeat writes to a fresh output directory.

## Check the archived data

```bash
a=research/uzu-prompt
shasum -a 256 -c "$a/sha256.txt"
node "$a/stats.mjs"
node "$a/plot.mjs"
```

The analysis validates process boundaries, completion lengths, token equality, reference checks and the captured stock timings. PNG rasterization depends on the local fonts. The [binary manifest](binaries.sha256) uses local cache paths.

## Build and check the CLI

After preparing the Mojo 1.2.0 GPU environment, tokenizer, native graph, QTIP tables and stock server, start with no LAB variables. The [decode input instructions](../uzu-decode/REPRODUCE.md#build-in-a-scratch-checkout) through `node experiments/trellis_isolated_inputs.mjs decode` create the pinned OpenAssistant input file and calibration chats. Stop before applying that study's patches.

```bash
set -euo pipefail
a=research/uzu-prompt
d=.cache/uzu/prompt
o=$(mktemp -d .cache/uzu/repeat-prompt-XXXXXX)
mkdir -p "$d/old"
cp "$a"/{config,sources}.json "$o/"
hash=$(node -p "require('./$a/sources.json').sha256")
cp ".cache/uzu/decode/$hash.json" "$d/"
bash experiments/build_trellis.sh --replay
cp .cache/uzu/qwen-s "$d/next"
cp .cache/uzu/force/replay "$d/replay"
clang -O2 experiments/trellis_memory.c -o "$d/memory"
patch -s -p0 -o "$d/prior.mm" < "$a/prior.patch"
lib="$PWD/.cache/stock-bin"
link_worker() {
    clang++ -Iexperiments -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
        "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
        -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$2"
}
link_worker "$d/prior.mm" "$d/old/qwen-s"
./qwen mirai --prefill "What is the capital of France?" 8
./qwen mirai --chat 64
```

Type `/exit` before measuring. The old binary uses the original unprefixed projection libraries. The build emits a second set prefixed with `p` using `-DLAYERED=1`. The measured build used the same library hashes as the clean build.

## Run the comparisons

Only one model process may run at a time for this comparison. The stock server binds to loopback port 18991. The HTTP runner reads its JSON configuration from the specified output directory and appends to it. Use a fresh directory for each trial.

```bash
node experiments/trellis_isolated.mjs "$o"
(
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_TILE=1024 LAB_LAYERED=1 LAB_TRELLIS_WORKER="$d/next"
node experiments/trellis_followup.mjs >"$o/followup.jsonl"
node experiments/trellis_sessions.mjs >"$o/sessions-final.jsonl"
node experiments/trellis_limits.mjs >"$o/limits.json"
node experiments/trellis_schedule.mjs >"$o/tile.jsonl"
LAB_STAGES=1 node experiments/trellis_shapes.mjs >"$o/shapes.jsonl" 2>"$o/stages.log"
)
```

The archived shape sweep used the double-buffer version before schedule selection. Repeating on the selected version measures its own stage times. The [dispatch test](dispatch.mjs) requires an extra, temporary worker. In the same shell, use the link function above.

```bash
patch -s -p0 -o "$d/session.mm" < "$a/metal4.patch"
patch -s -o "$d/dispatch.mm" "$d/session.mm" < "$a/dispatch.patch"
lib="$PWD/.cache/stock-bin"
link_worker() {
    clang++ -mmacosx-version-min=26.0 -Iexperiments -Iresearch/uzu-prompt -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
        "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
        -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$2"
}
link_worker "$d/dispatch.mm" "$d/dispatch"
LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_METAL4=1 \
  LAB_TRELLIS_WORKER="$d/dispatch" node "$a/dispatch.mjs" >"$o/dispatch.jsonl"
```

## Force numerical parity

Follow the [instrumented reference procedure](../uzu-decode/REPRODUCE.md#check-the-arithmetic) for the named trajectories, using `d=.cache/uzu/prompt` and the fresh output folder above. Allow about 40 GB for debug tensors. The live test regenerated the eight traces, checked the [per-trajectory digests](trace-hashes.json) against the earlier archive and removed its temporary buffers after verification. Run the selected worker with the full-prompt tile limit.

```bash
LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_LAYERED=1 LAB_TILE=1024 \
  "$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753} >"$o/parity.jsonl"
cmp "$o/parity.jsonl" "$a/parity.jsonl"
```

## Inspect other candidates

The [two-buffer](double.patch), [half conversion](half.patch), [single-buffer](single.patch) and [UInt32](u32.patch) diffs apply separately to the current Mojo source. The [Metal 4](metal4.patch) and subsequent [dual-kernel worker](dual.patch) diffs preserve the special harness used in [ab.mjs](ab.mjs). They are research variants. Apply only in a scratch checkout. The [screen](../../experiments/trellis_screen.mjs) takes an arm name and a pass number. It expects the corresponding libraries and worker to be selected before launch.

```bash
.cache/max/bin/mojo build -O3 --target-accelerator=apple-m4 "$a/import_check.mojo" -o "$d/probe"
"$d/probe"
.cache/max/bin/mojo build -O3 --target-accelerator=apple-m4 -DLAYERED=1 --emit asm \
  experiments/trellis_prefill.mojo -o "$o/k.s"
```

The saved compilation counts are from the pre-flag single-buffer variant and the UInt32 experiment. The main analysis reads the archived JSONL files next to the script. To examine new timings independently, use a copy of that directory and replace the corresponding data files and server log in the copy.
