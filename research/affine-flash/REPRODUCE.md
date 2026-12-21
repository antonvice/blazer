# Repeat on Apple M4

Use the [long-input prerequisites](../affine-long/REPRODUCE.md) for the pinned MLX 4-bit group-64 checkpoint, draft weights, tokenizer, compiler and C++ bridge. Run at the project root with no LAB overrides. Build the worker before its probes. The first build also builds the old worker and its dependencies.

```bash
set -eu
a=research/affine-flash
d=.cache/affine-flash
bash "$a/build.sh"
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o .cache/native/blazer
.cache/bench001/lm/bin/python research/affine-long/inputs.py
cmp .cache/affine-long/sources.json research/affine-long/sources.json
sha256sum -c research/affine-long/weights.sha256
for probe in bench panel check lean chunks; do bash "$a/build.sh" "$probe"; done
out=$(mktemp -d "$d/trial-XXXXXX")
```

For an incremental build, run `bash research/affine-flash/kernels.sh` followed by `bash research/affine-flash/build.sh worker`. Rebuild the four probes after a source change. The GPU kernels use the MAX Mojo toolchain to emit AIR and Xcode metallib to link each entry point. The CLI uses the existing project compiler.

## Numerical checks and probes

Run the commands in order, each as a separate process. The MLX shape probe includes a 2,048 × 65,536 attention call and needs substantially more memory than the lean checks.

```bash
"$d/lean" > "$out/reference.jsonl"
"$d/check" > "$out/check.jsonl"
"$d/panel" > "$out/panel.jsonl"
LAB_MIXED=1 "$d/panel" > "$out/mixed-panel.jsonl"
"$d/bench" > "$out/bench.jsonl"
LAB_MIXED=1 "$d/bench" > "$out/mixed-attn.jsonl"
LAB_MIXED=1 LAB_CACHE_Q=1 "$d/bench" > "$out/cached.jsonl"
.cache/bench001/lm/bin/python "$a/dispatch.py" > "$out/dispatch.jsonl"
```

- [Reference checks](check.patch) extend the [existing scalar check](../affine-long/check.mm) through the switch to fused kernels. Lean mode only loads two normalization vectors and the attention pipelines. Full mode also checks the Q4 and draft projections.
- [Attention](bench.mm) uses deterministic BF16 data. The old path runs scores, masked softmax, values and gate. The plain flash path computes an online softmax in a single SIMD group per eight queries and head. Prefixes s, n and c denote the partitioned version with explicit FP32 conversion, direct mixed precision and a cached BF16 query, respectively. A numeric name splits only the probability × value product. A suffix gives the partition count. At 128 queries each of the two final screens alternates four methods through two complete rotations after warmup. Durations are command-buffer GPU times in milliseconds. The separate qk, softmax and pv fields are single diagnostic calls. The pv field includes gating.
- [Panel tests](panel.mm) require bytewise equality to the previous projection before timing. Real weight matrices use generated BF16 activations. The two smaller probes require no full model.
- [MLX dispatch](dispatch.py) measures isolated operations on generated BF16 inputs, excluding allocation, with three wall-clock calls per shape. MLX returns ungated attention. The Mojo probe includes a gate. Loads differ. Do not turn the isolated MLX and Mojo numbers into a direct engine speed ratio.

## Whole requests

```bash
bash "$a/trial.sh" "$out/short" mojo/2048 flash/2048 flash/2048 mojo/2048 mlx/2048
bash "$a/trial.sh" "$out/document" strip/65536
node "$a/chunks.mjs" > "$out/chunks.jsonl"
bash "$a/trial.sh" "$out/controls" mojo/65536 mlx/65536
bash "$a/trial.sh" "$out/confirm" panel/4096 mojo/4096 mojo/4096 panel/4096 mlx/4096 mojo/1024 panel/1024 panel/1024 mojo/1024 mlx/1024
bash "$a/trial.sh" "$out/combined" flash/65536
./blazer mlx --mtp-flash --stdin 32 < .cache/affine-long/1024.txt
sed "s@d+'worker'@'.cache/affine-flash/worker'@" research/affine-long/edges.mjs > "$d/edges.mjs"
LAB_PANEL=1 node "$d/edges.mjs" > "$out/edges.jsonl"
```

The [runner](../affine-long/run.mjs) takes a local lock, checks the prompt hash before launch, waits for normal memory pressure, starts one worker and waits for exit. It checks the complete input token hash after each run. Mojo means the prior worker. Strip enables the 32-part mixed-precision kernel after 16K. Panel enables the 64 × 32 shared tile and disables fusion. Flash combines both. On a 2K input, panel and flash use the same arithmetic. The paired 2K pilot used the earlier flash binary, whose unused long path had 16 parts. MLX calls [stock stream_generate](../v0.01/mlx_worker.py) on the same checkpoint.

The [chunk study](chunks.mjs) loads each engine once. A dedicated worker limits input to 2,048 tokens and allocates space for up to 512 rows. It varies chunk size per request. In this study only, a negative chunk selects the panel kernel and its magnitude is the real size. A copy of the stock adapter passes the public prefill_step_size argument. Both engines repeat the same three settings in reverse order. The timer starts separately on each request.

Each worker warms up with one excluded short request. New requests start from empty history. Time to first token includes tokenization and first selection. Peak process footprint comes from macOS time -l, including startup. The load logs start with Unix seconds, memory pressure level and three load averages. The long run also records system-wide GPU utilization and cumulative swapouts. A resident application can compete for memory even when the worker intervals do not overlap.

Run `node research/affine-flash/report.mjs` with rsvg-convert installed to verify the archived measurements and render SVG and PNG figures. Use `--kernels` for just the attention comparison. New trial files stay in the separate output directory so repeated runs cannot overwrite the archive.
