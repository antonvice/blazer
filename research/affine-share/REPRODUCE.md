# Reproduce the M4 attention tests

Start with the [4-bit model and toolchain](../affine-flash/REPRODUCE.md). Use a single Apple M4 in Low Power Mode with a 32 GB configuration for the closest comparison. Run at the project root with no LAB overrides. Stop any competing inference first if you control it. Captures stay under the ignored `.cache/affine-share` directory. Use a new output directory for the logs.

```bash
set -eu
a=research/affine-share
d=.cache/affine-share
py=.cache/bench001/lm/bin/python
out=$(mktemp -d)
head -3 research/affine-long/weights.sha256 | shasum -a 256 -c -
cmp .cache/affine-long/sources.json research/affine-long/sources.json
bash research/affine-flash/kernels.sh affine_flash affine_share affine_stream affine_group
bash research/affine-flash/build.sh worker
bash research/affine-flash/build.sh lean
bash "$a/build.sh"
"$d/screen" > "$out/screen.jsonl"
"$d/screen" loopStrip vecStrip vecQuad > "$out/packed.jsonl" 2> "$out/packed.log"
"$py" "$a/document.py" capture > "$out/document.jsonl"
shasum -a 256 -c "$a/capture.sha256"
bash "$a/trial.sh" "$out/mlx-a" "$py" "$a/document.py" forward
LAB_DOC=1 LAB_REVERSE=1 bash "$a/trial.sh" "$out/mojo-a" "$d/screen" vecQuad twinStrip vecTwin
LAB_DOC=1 bash "$a/trial.sh" "$out/mojo-b" "$d/screen" vecQuad twinStrip vecTwin
bash "$a/trial.sh" "$out/mlx-b" "$py" "$a/document.py" reverse
"$py" "$a/reference.py" vecQuad twinStrip vecTwin > "$out/reference.jsonl"
bash "$a/trial.sh" "$out/group" "$d/screen" group8 group32
LAB_DOC=1 bash "$a/trial.sh" "$out/group-doc" "$d/screen" group8 group32
"$py" "$a/reference.py" group8 group32 > "$out/group-check.jsonl"
LAB_COMPACT=1 bash "$a/trial.sh" "$out/scalar" .cache/affine-flash/lean
LAB_DOC=1 bash "$a/trial.sh" "$out/compact-a" "$d/screen" worker compact
LAB_DOC=1 LAB_REVERSE=1 bash "$a/trial.sh" "$out/compact-b" "$d/screen" worker compact
"$py" "$a/reference.py" worker compact > "$out/compact-check.jsonl"
LAB_COMPACT=auto bash "$a/trial.sh" "$out/adaptive-scalar" .cache/affine-flash/lean
LAB_DOC=1 LAB_REVERSE=1 bash "$a/trial.sh" "$out/adaptive-a" "$d/screen" worker adaptive
LAB_DOC=1 bash "$a/trial.sh" "$out/adaptive-b" "$d/screen" worker adaptive
"$py" "$a/reference.py" worker adaptive > "$out/adaptive-check.jsonl"
```

Regenerate the archived plots with `node research/affine-share/report.mjs` and librsvg. To analyze a new trial instead, pass its output directory as the first argument. The [original hashes](binaries.sha256) cover the compact build. [Final hashes](final.sha256) cover the adaptive build. The harness evolved during screening. Earlier trials used the same kernels and measurement boundaries, with fewer variants and diagnostics.

## Whole requests

This is a separate test. Check available memory, system pressure and competing GPU work before starting. Stock MLX-LM peaked at 13.04 GB in the previous full run. The runner waits for normal pressure and acquires the existing project lock. It compares the prompt hashes and records every generated token.

```bash
bash research/affine-flash/trial.sh "$out/whole8" flash/8192 compact/8192 mlx/8192
bash research/affine-flash/trial.sh "$out/whole64" adaptive/65536 mlx/65536
bash research/affine-flash/trial.sh "$out/reverse8" mlx/8192 compact/8192 flash/8192
bash research/affine-flash/trial.sh "$out/repeat64" adaptive/65536 flash/65536
node research/affine-share/report.mjs "$out"
```

Inspect the 32-token sequences and compare first-token, complete-request and peak footprint measurements. A follow-up should run all three routes in opposite orders at 64K. A short prefix match leaves late logits, recurrent state and long-answer quality open.
