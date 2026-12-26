# Choosing GGUF kernels from measurements

Use `./blazer quantize --hardware FLOAT.gguf IMATRIX.gguf CONTROL.gguf` after [building the tools](../README.md#offline-checks). The regular command still optimizes the reconstruction score alone. The hardware option measures a fresh profile on the GPU that `./blazer devices` selects. It is opt-in and currently accepts a single dense source. For routed Qwen4 see [the 35B experiment](../qwen4/README.md).

**What changes** · GGUF fixes a storage type per tensor. Selecting that type at export also selects the family of kernels available to the runtime. Blazer measures the current device before writing those weights. It cannot switch the precision of an existing GGUF at launch. The backend still selects its implementation for each operation. The new option does not enable the experimental M4-only workers on other chips.

## Measurement

The [profiler](profile.cpp) groups candidate projections by columns, rows, expert count, activation layout and format. It runs one-token ggml matrix products on the chosen GPU, checks the computed values against dequantized CPU dot products and fails if the GPU cannot run a requested operation. It uses a deterministic synthetic row repeated to the real matrix dimensions, with separate weight buffers for dense copies. This keeps setup costs down. The workload excludes weight streaming, routing decisions and network latency. The Qwen4 case uses eight rotating IDs out of 256.

Each group gets four warmups and eleven synchronized timed samples per pass. There are two randomized orders and their reverses. Times are wall-clock microseconds per operation, including amortized submission and synchronization. They are neither device counter readings nor guaranteed to add up to a token latency. The dense test uses equal copy counts within a shape. Some small matrices can fit in cache.

The [selector](select.mjs) uses the median of four pass medians. It tries six relative prices of latency, stopping when the reconstruction proxy exceeds 105% of the quality-only optimum. It keeps the file budget fixed. A new recipe must improve the sum of estimated times in every pass. This rule is a heuristic. A live comparison and a new quality test are still necessary. The four passes influence selection and cannot serve as independent validation.

## M4 dense experiment

[First sweep](selection.json) · [First profile](m4-4b.json) · [Second sweep](export/selection.json) · [Second profile](export/profile.json) · [Exported types](export/types.txt) · [BF16 comparison](export/kl.txt)

On the first sweep every proposed change within the reconstruction bound lost at least one pass. The original allocation stayed. The second sweep selected 18 changes and predicted 2.03% lower summed projection time, with 0.64% higher proxy error. Both sweeps overlapped downloads and their timings varied sharply. A profile can fit transient load. Keep ordinary quantization as the default.

The M4 candidate is 2,815,259,648 bytes. SHA-256 is `9425c1d06f2b0ba36e6199f91e9e3bce2927940467fccd5cd5cfa00b305d6da7`. The [same server document](../m4.md) gave mean KL 0.016646 and 94.882% top-token agreement, compared with 0.016870 and 94.636% before adding the time term. This small difference is within the reported uncertainty.

![Matched 4B requests on the M4](hardware.png)

We served the two Blazer files in forward and reverse order on the same busy Mac, one process at a time. The [four launches](export/chats/) used a 4,096-token context, FP16 KV and 512-token batches. Both gave the requested ID twice. The [six paired requests](export/results.json) took 2.6% less time by geometric mean with M4 timings, but the M4 candidate won only three pairs. This result is too noisy to recommend changing the default.

## Local serving profiles

This is a separate test on the pinned **Qwen3.5-4B Q4_K_M**. It selects standard Metal, a Mojo recurrent QKV projection or the fused Mojo FFN gate/up kernel at launch. Run once on each M4 or M5 after building the native backend and fetching the default 4B file. The [QKV](../../step/REPRODUCE.md) and [FFN](../../inline/REPRODUCE.md) overlays require Apple's Metal compiler.

Both scripts read the local chip and pass `apple-m4` or `apple-m5` to the pinned Mojo GPU compiler. We cross-compiled both kernels on M4. The resulting [Metal libraries had identical digests](targets.txt) for both targets. A successful build provides no M5 latency data. Only build into fresh directories. If the installed overlays are current, skip the two build commands.

```sh
mkdir -p .cache/step .cache/inline
node experiments/build_step.mjs .cache/step/metal
node experiments/build_inline.mjs .cache/inline/single single
python3 research/blazer-quant/hardware/tune.py
./blazer serve --auto --explain
```

The tuner runs standard Metal and all installed overlays in both orders. Each launch gets a warmup and three 32-token requests. A candidate must match all six visible answers and prompt lengths, finish all 32 tokens, and reduce paired geometric mean request time by more than 10% in both passes. A winning overlay also has to dispatch its kernel on a traced arithmetic check. Selection uses the slower of its two relative results.

| M4 worker | First order vs standard | Reversed vs standard | Matching answers |
|---|---:|---:|---:|
| Mojo QKV | 5.7% slower | 8.2% faster | 6/6 |
| Mojo FFN | 10.1% slower | 6.0% slower | 6/6 |

[The measured M4 run](runtime.json) selected **standard Metal**. Separate arithmetic checks returned 43 and traced 48 QKV dispatches and 66 FFN dispatches respectively. The local file `.cache/native/metal-4b.profile` applies only to `serve --auto` on the default 4B model at 4,096 tokens with ordinary decode. Manual kernel, KV, memory-budget and fit options bypass it. Blazer checks the chip, Darwin release and modification times of the model, launcher, worker, backend and selected overlay. Re-run after a rebuild. No profile means standard Metal.

## Physical GPU checks

After [building the native worker](../../../README.md#choose-a-device) and fetching the default model, run `sh research/blazer-quant/hardware/physical.sh metal` on an Apple host, or replace `metal` with `cuda` on NVIDIA and `rocm` on AMD. It checks the auto-selected vendor and ID, verifies a positive layer offload in the model loader log and requires an exact answer. The M4 [offloaded all 33 layers and returned 43](metal-smoke.txt). Both unavailable vendors failed the check here. This verifies the inference path only. Benchmark the model on that host before recommending an optimization.

## Reproduction

Run from the repository root after the [4B trial](../m4.md#reproduce). Set `d` to its output directory.

```sh
sh research/blazer-quant/build.sh
node research/blazer-quant/hardware/test.mjs
./blazer quantize --hardware .cache/models/Qwen3.5-4B-BF16.gguf "$d/cal.gguf" "$d/fixed.gguf"
```

For the saved run, the following replays the decision without a GPU.

```sh
q=research/blazer-quant
dest=$(mktemp -d)
node "$q/hardware/select.mjs" "$q/4b/scores.txt" 2204958720 "$q/hardware/export/profile.json" "Apple M4" "$dest/selection.json" > "$dest/types.txt"
cmp "$dest/types.txt" "$q/hardware/export/types.txt"
```

**Hardware coverage** · M4 is measured. M5 has a cross-build and synthetic selector tests. CUDA and ROCm have synthetic selector tests. Collect a new profile on each target host, verify offload and compare fixed prompts before recommending a profile. No automatic reuse of M4 data on another chip.
