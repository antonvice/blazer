# Reproduce the MLX affine comparison

Run from the workspace root with Bash. [v0.01 setup](../v0.01/REPRODUCE.md) provides the pinned 2-bit and 4-bit files, MLX 0.32.4, MLX-LM 0.32.2, the Mirai worker, native Mojo graph object, stock tokenizer, Metal libraries and prompt text. The test target expects those existing paths. No new downloads are needed on this M4.

## Check the results without models

```bash
set -euo pipefail
a=research/affine
shasum -a 256 -c "$a/sha256.txt"
node "$a/score.mjs"
node "$a/plot.mjs"
```

## Try the research worker

Use the local artifact hashes in [trial.sha256](trial.sha256) and [v0.01](../v0.01/binaries.sha256) to check which binaries and MLX files ran. The build creates a separate executable. Use only the two verified local Qwen3.5-4B checkpoints. This is a fixed-shape development loader with group size 64, tied embeddings, BF16 scales and biases, and a 1,024-token total budget. Use a clean shell without other `LAB_*` overrides. The worker takes one JSON object per line with a raw templated prompt and a positive output limit.

```bash
d=.cache/affine
b=.cache/bench001
bash "$a/build.sh"
printf '%s\n' '{"prompt":"<|im_start|>user\nWhat is 17 + 26? Reply with the number only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n","limit":16}' | LAB_MLX="$b/mlx4" "$d/worker"
```

This returned `43`. Change the folder to `mlx2` for the low-bit experiment. The existing `./qwen mirai` continues to use its v0.01 weights and executable.

## New timing run

Use a separate scratch checkout with the same runtime cache. Before starting, set aside the existing output files in that checkout only. The scripts refuse to overwrite primary timings. The run sets no system power options. Recordings used Low Power Mode and the scorer checks this. Each process exits before loading another model. The long comparison uses five two-question launch blocks. The confidence intervals in the scorer are exploratory bootstraps over ten questions. They do not account for within-launch correlation.

```bash
mkdir -p "$d/previous" "$d/fixed"
for name in chats kernels repeats; do
    if [[ -e "$a/$name.jsonl" ]]; then mv -n "$a/$name.jsonl" "$d/previous/"; fi
done
node -e 'for(let [t] of require("./research/v0.01/checks.json"))console.log(JSON.stringify({prompt:"<|im_start|>user\n"+t+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",limit:16}))' > "$d/tasks"
for bits in 4 2; do
    LAB_MLX="$b/mlx$bits" "$d/worker" <"$d/tasks" >"$a/test$bits.jsonl"
done
head -1 "$d/tasks" | LAB_MLX="$b/mlx4" LAB_TRACE_DIR="$d/fixed" LAB_TRACE_LAYER=-2 "$d/worker"
"$b/lm/bin/python" "$a/trace.py" >"$a/fixed.log"
node "$a/run.mjs"
bash "$a/verify.sh"
bash "$a/repeat.sh"
node "$a/payload.cjs"
node "$a/score.mjs"
node "$a/plot.mjs"
```

The [trace check](trace.py) reports layer number, buffer, relative error at the first two and last positions, overall relative L2 error, cosine, mismatch count, and the first two values from each tensor. The FFN check holds the activation input fixed. First-token logits use a separate one-token probe with the MLX-LM generation path and the experimental worker. The [verification script](verify.py) asserts their winners agree with the measured requests in each engine. The [matrix repeats](repeat.sh) reverse and rotate the original launch order. Their timings supplement the initial correctness pass.
