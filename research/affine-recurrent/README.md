# What still delays Qwen3.5-4B's first token?

Apple M4 MacBook Air, 32 GB, Low Power Mode. [Pinned MLX 4-bit weights](../affine-long/weights.sha256) with a BF16 draft head. The [previous 64K measurement](../affine-flash/README.md) took 861.48 s to first token versus 743.28 s for stock MLX-LM. That 15.9% gap comes from **one run of each engine**. The tests here investigate its causes. They cannot establish a 99th percentile or close the gap on their own.

## Where to optimize

![Measured stage times before the first token](profile.png)

On a [real 2,048-token document](../affine-long/inputs.py), **56.6%** of measured stage time went to the feed-forward projections and **24.9%** to recurrent input and output projections. The recurrent state scan used 3.1%. Even halving the scan cost would save only about 1.5% of the measured GPU time if other stages were unchanged. The same packed matrix operation serves both larger costs.

The [diagnostic](profile.json) generated the same 32 tokens as [stock](../affine-flash/short.jsonl). [Stage timestamps](stages.jsonl) cover 16 target blocks of 128 rows, 15 draft primes and then decode. Positive counts identify target calls and negative counts identify auxiliary calls. The chart stops at the first output head. Profiling splits Metal encoders. Its 17.96 s sum of stage times is useful for attribution only.

## How context changes the bottleneck

![Four-layer replay at the ends of three context lengths](positions.png)

In a [separate replay](replay.mm), attention over the history took 2.8% of measured stage time near 2K, 29.3% at 16K and **56.4% at 64K**. The two 64K samples were 55.9% and 56.9%. The [nativeStrip kernel](../../experiments/affine_flash.mojo) took 98.2% and 99.2% of the two-kernel fused attention time. Reducing repeated key and value reads in that kernel is the next long-context experiment.

The replay runs the first three recurrent layers and the first attention layer. Each invocation processes a 128-token block using real weights, generated activations, fabricated key and value history and zeroed recurrent state. One warmup precedes two sweeps in opposite order. [Recorded samples](positions.jsonl) include other GPU activity during the timestamp intervals. This diagnoses one block near the end of a prompt. It cannot give a time to first token for an entire 64K document.

## Projection experiment

[Mojo kernels](../../experiments/affine_recurrent.mojo) vary the tile shape, reduction width and whether adjacent threadgroups advance through tokens or output channels first. Four SIMD groups share BF16 activations and unpacked 4-bit weights. Accumulation uses FP32. The [screen](tiles.mm) used five real matrices, generated nonzero activations and 47 and 128 rows. All 90 outputs matched the existing shared kernel byte for byte. Each 128-row timing is a median of 18 calls rotating through nine candidates. These are the same measurements used to choose the candidates.

| Projection | Input × output width | Original ms | Selected ms | Candidate |
|---|---:|---:|---:|---|
| Recurrent input | 2,560 × 12,352 | 24.62 | 18.50 | walkSquare |
| Recurrent output | 4,096 × 2,560 | 7.18 | 4.82 | bigSquare |
| Gate and up | 2,560 × 18,432 | 39.89 | 31.92 | square |
| Down | 9,216 × 2,560 | 12.89 | 10.03 | bigSquare |
| Attention input | 2,560 × 10,240 | 18.34 | 18.34 | tall |

[All kernel timings](tiles.jsonl) · [Dispatch changes](worker.patch) · [Statistics](stats.json)

### What happened in complete requests

Each row pairs two fresh processes. Each process warmed up once, then tokenized the same document, selected the first token and generated 32 tokens total. The new worker uses the selected tiles on full blocks. The previous worker uses the shared tall tile. **All eight responses matched stock token for token.** This checks the generated prefix. Recurrent state, all logits and answer quality remain separate tests.

| Input | Order | Original TTFT | Candidate TTFT | Original total | Candidate total |
|---:|---|---:|---:|---:|---:|
| 1,024 | Original first | 40.48 s | 40.65 s | 51.88 s | 51.70 s |
| 1,024 | Candidate first | 34.90 s | 40.48 s | 43.48 s | 55.71 s |
| 2,048 | Candidate first | 84.30 s | 79.61 s | 97.63 s | 89.37 s |
| 2,048 | Original first | 93.79 s | 66.76 s | 104.13 s | 76.67 s |

**Keep the previous default.** The candidate lost both first-token comparisons at 1K and won both at 2K. Only one benchmark worker ran at a time, but other programs were doing inference. The [system monitor](pairs-load.log) recorded elevated pressure in 125 of 176 samples and 5,127,005 additional swapouts. The scheduler paused during the third process. The [internal timers](pairs.jsonl) exclude that wait. The previous shared worker averaged 6.53 s to first token at 1K under much lighter load. Comparing these new times with a historical MLX-LM time would misstate performance.

### Repeat with stock MLX-LM

![Two runs per backend in reverse order, with time to first token, total and peak memory](repeat.png)

The [six additional requests](repeat.jsonl) used the same 1,024-token input and returned identical 32-token sequences. Each engine ran twice, in opposite orders. The following arithmetic means describe this sample only.

| Route | First token | Full request | Peak process footprint |
|---|---:|---:|---:|
| Original Mojo | 23.74 s | 31.14 s | 3.00 GB |
| Candidate Mojo | 22.95 s | 29.96 s | 3.00 GB |
| Stock MLX-LM | 20.24 s | 30.14 s | 3.94 GB |

The candidate saved 3.3% to first token and 3.8% overall versus the original in this repeat. It took 13.4% longer to first token than stock and used 23.9% less peak process memory. Each beat the other once on full requests. Their 0.6% average total time difference is much smaller than the variation between runs. The [monitor](repeat-load.log) recorded elevated pressure in 89 of 106 samples including the initial wait. A quiet repeat is still needed. None of these short inputs activates the long-context scratch change.

## Memory

The [fused attention path](../affine-flash/worker.patch) starts beyond 16,384 positions. It now stores its partial sums in the same Metal buffer that held the short-context scores. The two operations never use the buffer at the same time. At 128 queries and 16 heads, scores require 128 MiB and the 32 × 260 partial values per query and head require 65 MiB. One 128 MiB allocation replaces 193 MiB of scratch. Actual peak process savings on a fresh 64K run remain unmeasured.

[Fifteen comparisons](attention.jsonl) against the scalar path passed after this change, including the crossover, partial tiles and position 66,559. Worst relative L2 error was 0.000293 against a limit of 0.005. The eight short paired requests above preceded the scratch change. Their lengths keep them below the crossover.

## Local model support

The [smoke test](models.mjs) asks for six times seven with 12 output tokens, extended to 256 for Glimmer. It exercises real CLI execution. The [individual results](models.jsonl) include the answer, backend and macOS process footprint. The latter can omit memory-mapped weights and does not measure total GPU residency. A match means that the final answer contains 42. The test does not grade instruction following, measure steady throughput or establish a model's general quality.

| Checkpoint | Route | Result |
|---|---|---|
| Qwen3.5-0.8B GGUF UD-IQ2_M, Q4_K_M, Q8_0 | Project llama.cpp on Metal | All three included 42 |
| Qwen3.5-0.8B MLX 4-bit | MLX-LM | 42 |
| Qwen3.5-4B MLX 4-bit | Custom Mojo worker and stock MLX-LM | Both returned 42 |
| Qwen3.5-4B MLX 2-bit | Custom Mojo worker and stock MLX-LM | Identical repeated punctuation. The [previous 12 checks](../affine-tile/README.md) also failed |
| SmolLM2-135M Instruct GGUF Q4_K_M | Project llama.cpp on Metal | Generated text but answered 12 |
| Muse Glimmer 1.5 30B IQ3_XXS | Project llama.cpp on CPU | Began generating, then hit the 12-token limit before the final answer |
| Muse Glimmer 1.5 30B IQ3_XXS | Project llama.cpp on Metal | 42 with a 256-token allowance |

The [loopback API check](server.json) received HTTP 200 with the answer 42 from Qwen3.5-0.8B MLX 4-bit. Interactive chat generated text and quit on `q`. That interface used the checkpoint's default thinking mode and reached the 24-token test cap before answering. The API and single-prompt tests disabled thinking. Run MLX-LM's development server only on a trusted local machine.

The compatibility routes rely on the model support in the installed backends. Custom kernels are selected only for the two named aliases on base M4. M5 hardware was unavailable.

The large-model case now uses **Muse Glimmer 1.5 30B Uncensored IQ3_XXS** in place of Qwen 35B. The [local GGUF header](glimmer.json) identifies a 52-layer `muse-glimmer` model with six storage types and no embedded draft head. The 1,048,576-token training context is metadata. The first smoke used the explicit 11.14 GB file path, CPU memory mapping and 512 tokens of context. It entered reasoning despite the CLI's `--reasoning off` setting. The updated case uses Metal, 1,024 tokens of context and up to 256 output tokens, scores only the final answer and checks whether the file is already open. The correct answer took 262.6 s from process launch to exit under heavy system load. That duration includes startup and reasoning. The different token budgets preclude a CPU versus Metal speed comparison.

## Reproduction

Start with the [M4 setup](../affine-flash/REPRODUCE.md). Use a fresh output directory, no other inference jobs and no LAB overrides. From the project root run the following commands in order.

```bash
set -eu
a=research/affine-recurrent
d=.cache/affine-recurrent
out=$(mktemp -d)
bash research/affine-flash/kernels.sh affine_recurrent
bash research/affine-flash/build.sh worker
bash research/affine-flash/build.sh lean
for probe in tiles replay worker; do bash "$a/build.sh" "$probe"; done
.cache/affine-flash/lean > "$out/attention.jsonl"
"$d/tiles" > "$out/tiles.jsonl"
"$d/replay" 2> "$out/positions.jsonl"
LAB_PANEL=1 LAB_STAGES=1 LAB_MLX=.cache/bench001/mlx4 "$d/worker" \
  < .cache/affine-long/2048.json > "$out/profile.json" 2> "$out/profile.log"
grep '^{' "$out/profile.log" > "$out/stages.jsonl"
bash research/affine-flash/trial.sh "$out/pairs" \
  base/1024 tuned/1024 tuned/1024 base/1024 tuned/2048 base/2048 base/2048 tuned/2048
bash research/affine-flash/trial.sh "$out/repeat" \
  base/1024 tuned/1024 mlx/1024 mlx/1024 tuned/1024 base/1024
node "$a/report.mjs"
bash experiments/test_local_models.sh
node "$a/models.mjs" "$out/models.jsonl"
node "$a/server.mjs" > "$out/server.json"
```

The report validates the archived inputs, token sequences, process intervals and numerical checks. It uses Node and rsvg-convert. Keep new trial files in the separate output directory.
