# Reproduce the M4 decode experiments

Start at the project root. Use the pinned assets and toolchains from [the tiled worker](../affine-tile/README.md), including the previous worker binary and both local MLX-LM and tokenizer files. The lookup test uses the project’s compiled Mojo draft object. Run in a clean environment without any LAB overrides. Keep other engines stopped. Check the local binary receipts separately from the portable evidence.

## Replay the archived analysis

```bash
set -eu
a=research/affine-decode
shasum -a 256 -c "$a/sha256.txt"
node "$a/score.mjs"
node "$a/plot.mjs"
for t in profile chats; do rsvg-convert "$a/$t.svg" -o "$a/$t.png"; done
```

## Build and run

```bash
set -eu
a=research/affine-decode
d=.cache/affine-decode
bash "$a/build.sh"
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o .cache/native/blazer
./blazer mlx --fused "What is 17 + 26? Answer with the number." 16
```

The worker can also read one JSON object per line containing a templated prompt and a token limit. Set LAB_MLX=.cache/bench001/mlx4 for that interface. LAB_AFFINE_FAST=1 selects the fused kernels, LAB_AFFINE_OVERLAP=1 enables command preparation. Unset the corresponding variable to disable a feature. Stage profiling disables overlap.

## Collect fresh receipts

```bash
set -eu
a=research/affine-decode
d=.cache/affine-decode
bash "$a/build.sh" probe
bash "$a/build.sh" replay
bash "$a/pair.sh"
out=$(mktemp -d "$d/run-XXXXXX")
bash "$a/profile.sh"
cp "$d/stages.jsonl" "$d/steps.jsonl" "$out/"
for i in '' 2 3; do "$d/probe" >"$out/screen$i.jsonl"; done
node "$a/calibrate.mjs"
node "$a/run.mjs" "$out/chats.jsonl"
"$d/replay" <"$a/forced.jsonl" >"$out/replay.jsonl"
head -1 "$d/jobs" | LAB_AFFINE_FAST=1 LAB_MLX=.cache/bench001/mlx4 LAB_STAGES=1 "$d/worker" >"$out/reply" 2>"$out/fused.log"
grep '^{' "$out/fused.log" >"$out/fused.jsonl"
node "$a/pair.mjs" >"$out/pair.jsonl"
bash "$a/lookup.sh" >"$out/lookup.jsonl"
```

The calibration script prints its private scratch directory containing cal.jsonl and raw logits. The same-process and lookup runners intentionally read the archived chat receipts to retain the exact workload. The pair runner requires every generated token to match the frozen control. The replay consumes the archived prompt IDs and greedy tokens in forced.jsonl. Reruns leave the original evidence in place. The score and plot scripts use the archived directory by default.
