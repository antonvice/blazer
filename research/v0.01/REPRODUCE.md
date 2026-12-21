# Reproducing v0.01

All commands run in Bash at the workspace root. The engine and its kernels are unchanged for this report. The [protocol](protocol.md) and [initial manifest](initial.sha256) precede measurement. A [second manifest](frozen.sha256) records the startup fix. The retained results include one [launch log](sessions.jsonl), [request file](measure.jsonl) and [backend log](process.log).

## Startup recovery

At launch 14 the Uzu process printed its startup message but refused the first loopback connection. The [initial log](initial.log) records the failure. It preceded the warm-up and contributed no measurements. After 13 complete launches, the driver gained a bounded retry on connection refusal during warm-up only. It also gained `resume` for a strictly complete prefix of launches. The [reverse patch](initial.patch) reconstructs the first runner. We resumed the planned order and kept all earlier measurements. The session log includes 36 successful launches and one incomplete launch. The scorer checks chronology including that failure. No timed requests were retried.

## Inspect and rescore

Use Node 26.3 and librsvg 2.62.3. No inference hardware or model downloads are needed to regenerate the statistics from the checkout. Graphics may differ with font and renderer versions. The scripts read the files next to them.

```bash
set -euo pipefail
a=research/v0.01
shasum -a 256 -c "$a/sha256.txt"
node "$a/score.mjs"
node "$a/plot.mjs"
```

## Prepare a separate run

Use the [M4 build and input instructions](../uzu-early/REPRODUCE.md#build-the-two-workers) for the Mirai runtime and [original model setup](../uzu/REPRODUCE.md#pinned-public-inputs) for the converted weights and vendor binary. Use the current worker installed at `.cache/uzu/qwen-s` without schedule or kernel overrides. The [build manifest](../uzu-early/installed.sha256) identifies it. Reuse the prior packed libraries and the [OpenAssistant manifest](../uzu-early/sources.json). Its cached prompt text can be reconstructed with `node research/uzu-early/inputs.mjs` from the existing source shards. The comparison verifies its SHA-256 before loading a worker.

The host was an Apple M4 with 32 GiB. The stock llama.cpp build reported 13146, revision `963971fd8`. Use the project's stock build under `.cache/stock-bin` and quantizer from `.cache/stock-build/bin`. The [base file hashes](../solo/weights.sha256) cover [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) BF16, its BF16 GGUF conversion, and [Unsloth Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF). The native [Mirai source](https://huggingface.co/trymirai/Qwen3.5-4B-S/blob/e7cb93ffb051446c1e5d540ba44dc77adb7537a6/README.md) and the common split layout are pinned in the [Mirai hashes](../uzu/weights.sha256).

Use a clean cache for generation, or skip conversion and compare existing files to the [run manifest](binaries.sha256). Rebuilding can change binary hashes. No credentials or remote model code are needed to convert the local files. Only MLX-LM uses the Python environment. Its [adapter](mlx_worker.py) calls the standard [MLX-LM](https://github.com/ml-explore/mlx-lm) loading and generation routines.

```bash
d=.cache/bench001
mkdir -p "$d" .cache/uzu/early
clang -O2 experiments/trellis_memory.c -o .cache/uzu/early/memory
uv venv -p 3.13 "$d/lm"
uv pip install --python "$d/lm/bin/python" -r "$a/versions.txt"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for bits in 4 2; do
    "$d/lm/bin/mlx_lm.convert" --hf-path .cache/models/max-Qwen3.5-4B --mlx-path "$d/mlx$bits" -q --q-bits "$bits" --q-group-size 64
done
.cache/stock-build/bin/llama-quantize .cache/models/Qwen3.5-4B-BF16.gguf "$d/q2.gguf" Q2_K
```

For the direct input checks, point MLX-LM `load` at the original Mirai directory and `llama-server -m` at its original safetensors file. The measured [MLX-LM](probe-mlx.log) and [llama.cpp](probe-llama.log) errors concern these pinned programs. No alternate loaders or dequantized emulations were used. The stock runtime tests use the models prepared above.

## Repeat timing

Keep port 19836 free. Run in the same power mode and avoid other inference work. The smoke test is independent from the scored trial. Each engine is fully closed before its successor is launched. The main script refuses to overwrite recorded measurements. A repeat runs in a sibling folder to preserve the v0.01 results.

```bash
o=$(mktemp -d research/repeat-v001-XXXXXX)
cp "$a"/{score.mjs,plot.mjs,checks.json} "$o/"
node "$a/run.mjs" "$(mktemp -d "$d/smoke-XXXXXX")" smoke
node "$a/run.mjs" "$o"
node "$o/score.mjs"
node "$o/plot.mjs"
```

The only scored same-weight pair is the native worker versus Uzu. Each launch processes five full tasks, then five one-token probes, then two literal checks. Each question contributes once per configuration. One engine receives the same position in the running order exactly once across six blocks, and each ordered predecessor pair occurs once.

The [scorer](score.mjs) validates launches, order, input identity where visible and row counts. Paired time saved is 100 × (1 − ours / Uzu), with the analogous ratio reversed for rate gains. Intervals use 10,000 deterministic bootstrap samples separately by question and by five-question launch block. Six blocks offer limited precision. The median of paired changes can differ from the ratio of separately reported medians.
