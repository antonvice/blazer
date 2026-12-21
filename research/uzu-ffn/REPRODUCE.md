# Repeating the M4 fusion trial

The [protocol](protocol.md) and [binary hashes](binaries.sha256) identify the primary measurement. For the offline analysis use Node 26 and librsvg from the project root.

```bash
shasum -a 256 -c research/uzu-ffn/sha256.txt
node experiments/trellis_ffn_stats.mjs
node experiments/trellis_isolated_stats.mjs research/uzu-ffn
node experiments/trellis_isolated_plot.mjs research/uzu-ffn
```

The renderer uses system fonts. Compiler and PNG hashes can change across machines. Calibration files with numbers in their names refer to the plan IDs in [the experiment log](EXPERIMENTS.md).

On the original machine, the scored copies of 16 shared libraries remain in the local cache after installing the CLI. Check both builds separately. The first command redirects only those paths in the frozen manifest.

```bash
sed -E 's|  \.cache/uzu/air/([vegj][0-9]{2}\.metallib)$|  .cache/uzu/ffn/scored/\1|' research/uzu-ffn/binaries.sha256 | shasum -a 256 -c -
shasum -a 256 -c research/uzu-ffn/installed.sha256
```

## Prepare a scratch checkout

Use Bash, a clean shell with no LAB variables, a fresh output directory and no other model servers. The build replaces local executables. Follow the [pinned M4 setup](../uzu/REPRODUCE.md) through conversion. Keep the GGUF tokenizer, Mojo GPU 1.2.0, Metal 4, stock Uzu 0.7.5, graph object and the converted [Mirai 4B-S weights](../uzu/weights.sha256). Use OpenAssistant validation offsets 0 to 2100 in steps of 100 following [the data setup](../solo/REPRODUCE.md).

```bash
set -euo pipefail
a=research/uzu-ffn
d=.cache/uzu/ffn
o="$d/repeat"
mkdir -p "$d/old" .cache/uzu/long
mkdir "$o"
node experiments/fuse_inputs.mjs .cache/uzu
node experiments/trellis_inputs.mjs final
node experiments/trellis_isolated_inputs.mjs ffn
cp "$a"/{config,sources,reference}.json "$o/"
patch -p0 <"$a/previous.patch"
bash experiments/build_trellis.sh
cp -R .cache/uzu/{qwen-s,air} "$d/old/"
patch -R -p0 <"$a/previous.patch"
bash experiments/build_trellis.sh --replay
cp .cache/uzu/qwen-s "$d/next"
cp .cache/uzu/force/replay "$d/replay"
cp .cache/uzu/air/packed.metallib "$d/fused.metallib"
clang -Wall -Werror experiments/trellis_memory.c -o "$d/memory"
# Both measured workers used the same established decode and 16/32/64 prefill libraries.
cp "$d"/old/air/{v,e,g,j}{26,46,47,48}.metallib .cache/uzu/air/
```

## Verify numerics before timing

Use the [Uzu debug build and trace instructions](../uzu-packed/REPRODUCE.md#forced-comparison) with **d set to .cache/uzu/ffn**. Run only the two capture loops after preparing the patched source. Use port 18991 on loopback and allow 45 GB of temporary disk. The debug build runs by itself and supplies the reference input IDs, convolution histories, recurrent state and logits. The stock executable is used for timing.

```bash
LAB_STATE="$d/fused.metallib" LAB_FFN=7 LAB_PACKED_PREFILL=1 LAB_TILE=64 \
  "$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753} >"$o/parity.jsonl"
cmp "$a/parity.jsonl" "$o/parity.jsonl"
LAB_STATE="$d/fused.metallib" LAB_FFN=7 LAB_PACKED_PREFILL=1 \
  LAB_TRELLIS_WORKER="$d/next" node experiments/trellis_limits.mjs
```

To verify the raw tensors, use the digest convention in the linked trace instructions and the [per-task digests](trace-hashes.json). The archive excludes prompts, responses and raw model buffers.

## Score and visualize

The host should be idle. The [runner](../../experiments/trellis_isolated.mjs) starts one process, warms it, handles the block, records its exit and only then moves on. Use a fresh output directory after any incomplete process. The old packed worker uses its own state library. Both lab workers are tested through the same HTTP adapter.

```bash
node experiments/trellis_isolated.mjs "$o"
# Reuse the separate calibration screens for the diagnostic panel only.
cp "$a"/{combined,confirm,stages-0,stages-4,stages-7,stages-15,stages-31}.jsonl "$o/"
node experiments/trellis_isolated_stats.mjs "$o"
node experiments/trellis_isolated_plot.mjs "$o"
```

## Repeat the retained kernel comparisons

Run outside the scored trial. The per-request plan selector is enabled by LAB_FFN. The fixed-length cases use one repeated token. The other screens use the six known questions in the local chat cache.

```bash
(
  export LAB_FFN=0 LAB_TRELLIS_WORKER="$d/next" LAB_STATE="$d/fused.metallib" LAB_PACKED_PREFILL=1
  node experiments/trellis_ffn_screen.mjs 0,1,2,3 2 8 >"$o/decode.jsonl"
  node experiments/trellis_ffn_screen.mjs 0,4 4 2 17,24,33,40,48 >"$o/tiles.jsonl"
  node experiments/trellis_ffn_screen.mjs 0,4,7,15,31 2 16 >"$o/combined.jsonl"
  node experiments/trellis_ffn_screen.mjs 0,7,15,31 2 40 >"$o/confirm.jsonl"
  node -e 'for(let i=0;i<4;i++)for(let n of [24,32,35])for(let plan of (i%2?[31,15,7,4,0]:[0,4,7,15,31]))console.log(JSON.stringify({prompt:" foo".repeat(n),batch:64,limit:3,plan}))' | \
    LAB_STAGES=1 "$d/next" >"$d/prof.out" 2>"$d/prof.log"
)
```

The diagnostic log has three stage records per prompt in order, one prefill then two decode steps. The [profile helper](../../experiments/trellis_profile.h) adds separate Metal encoders to obtain timestamps. Scoring leaves it disabled. The rejected threadgroup, mixed-storage and direct-exponential prototypes are archived as measurements and patches rather than installed worker options.
