# Qwen3.5 inference on Apple M4

The later [Qwen Mac release](../mac-release/REPORT.md) adds the complete weight inventory, real long-context measurements, document OCR and session tests.

## Engineering decision

Use Mojo for model graphs and shared operators. Keep an assembly specialization when a measured gain or a numerical requirement justifies it. One such requirement appeared in Q6_K. The reference rounds its FP32 product before accumulating. A single ARM multiply in the Mojo kernel preserves that rounding, and the tested Q6_K outputs match exactly.

On the baseline Q4_K_M, CPU decode measured **45.1 tok/s** in pristine llama.cpp, **46.2** with the Mojo graph, RMSNorm and recurrent kernels, and **43.0** with Mojo packed matvecs as well. Metal decode measured **54.3 tok/s** in llama.cpp and **57.0** in our build. Both builds execute the same GPU shaders. Host load and graph construction can affect these timings.

The earlier M4 microbenchmarks put two-row Mojo Q4_0 matvec within 0.6% of handwritten assembly on three matrix shapes. Assembly was about 3 ns faster for bare RMSNorm at width 1,024. Those isolated timings justify keeping the assembly oracle and measuring each replacement in the full model. [Assembly, NEON and Mojo microbenchmarks](../MOJO.md)

Across the full-model experiments the strongest engineering result is reuse with exact numerical parity. Speed advantages moved with the experiment. Repeating Q8_0 CPU prefill reduced its apparent advantage from 45.4% to 6.3%. Alternating the two GGUF engines at 1,024 input tokens reduced the apparent Metal decode gap to a 0.8% paired advantage for our build. MLX LM produced the highest median generation rate in the three-engine comparison at every tested length. Profile the running Metal graph at 1K before choosing another kernel to rewrite.

## Matched llama.cpp benchmark

Both binaries are release builds from the pinned Unsloth llama.cpp source b13146-mix-b2e591c, commit `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. The reference tree is pristine. Each run uses the identical GGUF, one sequence, four threads, weight repacking and flash attention. PP128 processes 128 input tokens in a batch. TG128 generates 128 one-token steps in a separate test. These compute timers exclude loading, tokenization and HTTP startup. Each configuration has four processes and two samples per process, with the variant order reversed on alternating rounds. The table gives medians of the four process medians. Changes are the median of four within-round throughput ratios. Wins count rounds with higher decode throughput. RSS is median process peak resident size. It includes loading and both benchmark phases. [Weights and source pins](../../engine/models.json) · [Build hashes and host](environment.json) · [Raw throughput samples](throughput.csv) · [Paired changes and ranges](statistics.json)

| GGUF | Device | Implementation | PP128 tok/s | Paired Δ | TG128 tok/s | Paired Δ | Decode wins / 4 | Peak RSS MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | CPU | llama.cpp | 204.6 | — | 45.1 | — | — | 1,204 |
| Q4_K_M | CPU | Mojo | 202.1 | +4.2% | 46.2 | +3.1% | 3 | 1,206 |
| Q4_K_M | CPU | Mojo + packed | 208.3 | +7.1% | 43.0 | -4.3% | 1 | 1,206 |
| Q4_K_M | Metal | llama.cpp | 890.0 | — | 54.3 | — | — | 728 |
| Q4_K_M | Metal | Mojo | 722.1 | -21.9% | 57.0 | +3.0% | 3 | 727 |
| Q4_0 | CPU | llama.cpp | 265.0 | — | 45.2 | — | — | 1,147 |
| Q4_0 | CPU | Mojo | 266.1 | +8.2% | 42.2 | -2.6% | 1 | 1,146 |
| Q4_0 | CPU | Mojo + packed | 249.2 | +0.9% | 41.1 | -9.7% | 1 | 1,146 |
| Q4_0 | Metal | llama.cpp | 1,109.9 | — | 57.7 | — | — | 703 |
| Q4_0 | Metal | Mojo | 868.5 | -23.2% | 47.8 | -18.0% | 1 | 701 |
| Q8_0 | CPU | llama.cpp | 276.7 | — | 40.8 | — | — | 1,742 |
| Q8_0 | CPU | Mojo | 418.3 | +45.4% | 40.0 | -2.6% | 1 | 1,740 |
| Q8_0 | CPU | Mojo + packed | 326.2 | +19.9% | 39.0 | -4.6% | 2 | 1,741 |
| Q8_0 | Metal | llama.cpp | 1,083.7 | — | 38.7 | — | — | 989 |
| Q8_0 | Metal | Mojo | 1,193.2 | +11.9% | 39.6 | +9.6% | 3 | 991 |

![CPU and Metal throughput, with all process medians](throughput.png)

Apple M4, 10 CPU cores including four performance cores, 10 GPU cores, 32 GiB unified memory, macOS 26.6.2 build 25G83, Apple clang 21.0.0 and Mojo 1.2.0. Other applications and system indexing were active. Clocks, thermal state and core affinity were uncontrolled. Four rounds support an engineering decision about defaults, with limited precision for small differences.

Q8_0 CPU prefill had the largest initial paired gain with standard Mojo operators (+45.4%, 4/4 rounds). A separate prefill-only repeat measured 194.3 tok/s for llama.cpp and 203.9 for Mojo, a median paired change of +6.3% with 4/6 wins. [Independent repeat](recheck-Q8_0-prefill.csv)

## Individual packed CPU matvecs

These single-thread runs use generated packed weights and Q8 activations with the same layouts and dimensions as model projections. Every output was checked against the pinned ARM implementation before timing. Each of nine rounds alternates which implementation runs first. Smaller matrices use six calls per sample and vocabulary-sized matrices use one. The percentage is the median paired change in latency. Negative means the Mojo matvec completed sooner. [Raw operator timings](operators.csv)

| Format | Rows × columns | llama.cpp µs | Mojo µs | Paired latency Δ |
|---|---:|---:|---:|---:|
| Q4_0 | 3,584 × 1,024 | 95.0 | 96.4 | +1.1% |
| Q4_0 | 1,024 × 3,584 | 95.0 | 96.2 | +0.9% |
| Q4_0 | 248,320 × 1,024 | 6,598.7 | 6,673.7 | +1.1% |
| Q4_K | 3,584 × 1,024 | 98.6 | 112.7 | +14.5% |
| Q4_K | 1,024 × 3,584 | 98.7 | 112.8 | +14.4% |
| Q5_K | 3,584 × 1,024 | 242.4 | 305.8 | +14.2% |
| Q5_K | 1,024 × 3,584 | 176.2 | 200.6 | +13.6% |
| Q6_K | 3,584 × 1,024 | 179.1 | 197.6 | +10.9% |
| Q6_K | 1,024 × 3,584 | 206.2 | 225.8 | +10.2% |
| Q6_K | 248,320 × 1,024 | 14,033.1 | 17,813.5 | +14.6% |
| Q8_0 | 3,584 × 1,024 | 150.3 | 174.6 | +3.1% |
| Q8_0 | 1,024 × 3,584 | 143.5 | 148.7 | +3.1% |
| Q8_0 | 248,320 × 1,024 | 10,864.9 | 11,538.0 | -5.4% |

The upstream ARM routine had lower paired latency in 12 of 13 format/shape combinations. The exception was the vocabulary-sized Q8_0 projection. Across the K-quants, the Mojo routines took 10–15% longer. Keep the existing ARM paths enabled by default. A change for one projection needs a full-model decode measurement before enabling it.

![Latency change of the packed Mojo CPU kernels](operators.png)

## Correctness and reuse

The three files occupy 497.3 MiB for Q4_0, 524.2 MiB for Q4_K_M and 795.0 MiB for Q8_0. The Q4_K_M label covers 113 Q4_K, 18 Q5_K, 27 Q6_K and one Q8_0 tensor, alongside 176 FP32 tensors. The Q4_0 file also contains three Q4_1 tensors and mixed K-quants. Dispatch checks the actual tensor format and packing. Q8_0 contains 195 Q8_0 and 140 FP32 tensors.

| Model | Device | Greedy IDs matched | Max logit error | Recurrent tensors per snapshot | Max state error |
|---|---|---:|---:|---:|---:|
| Qwen3.5-0.8B-Q4_K_M | CPU | 128/128 | 0 | 36 | 0 |
| Qwen3.5-0.8B-Q4_K_M | Metal | 128/128 | 0 | 36 | 0 |
| Qwen3.5-0.8B-Q4_K_M | CPU → Metal | 127/128 | 1.885 | 36 | 0.62268 |
| Qwen3.5-0.8B-Q4_0 | CPU | 128/128 | 0 | 36 | 0 |
| Qwen3.5-0.8B-Q4_0 | Metal | 128/128 | 0 | 36 | 0 |
| Qwen3.5-0.8B-Q8_0 | CPU | 128/128 | 0 | 36 | 0 |
| Qwen3.5-0.8B-Q8_0 | Metal | 128/128 | 0 | 36 | 0 |
| Qwen3.5-4B-Q4_K_M | CPU | 32/32 | 0 | 48 | 0 |
| SmolLM2-135M-Instruct-Q4_K_M | CPU | 16/16 | 0 | — | 0 |

Each step compares the full vocabulary against the identical quantized weights on a common token history. This measures implementation parity. Quantization quality against the original floating-point checkpoint was outside this experiment. The CPU-to-Metal row uses the CPU reference continuation for both probes. Checkpoints cover convolution history and Gated DeltaNet state after the prompt and after up to 31 and 127 further input tokens. Same-backend equality also establishes the same free-running choice for each test with its own reference history. The cross-device test measures numerical drift under teacher forcing. A close greedy choice can change subsequent free generation. [Numerical results, prompts and kernel traces](validation.json)

All eight same-backend full-vocabulary logit files and all 20 saved recurrent-state files were byte-identical to the reference, covering 816 greedy choices. The 4B checkpoint runs the same Mojo Qwen layer builder as 0.8B. SmolLM2 uses the Llama decoder and the same Mojo dense SwiGLU, RMSNorm and compatible quantized operators. Its different vocabulary and shapes provide a second-family check. The packed ARM kernels also passed 180 deterministic matrix comparisons across five weight formats, covering multiple row groups and block counts. [Quantized operator checks](quant-checks.txt)

## Multi-token prediction and vision

One draft head proposes up to three tokens. Both engines use upstream target verification and recurrent rollback. The shared Mojo graph builds the NextN embedding/hidden projection and dense feed-forward subgraph. A separate 48-token test runs MTP on all three quantizations and both devices with the packed CPU kernels enabled. [Packed MTP token checks](quant-mtp.json) Two uncached prompts each generate exactly 128 tokens at temperature zero in three requests after warmup. Acceptance is accepted draft tokens divided by proposed draft tokens. Absolute rates come from the server's output-token timer. [Every generated ID, acceptance count and timing](speculative.json)

| Device | Prompt | llama.cpp standard | llama.cpp MTP | Mojo standard | Mojo MTP | Mojo MTP Δ | Accepted | Same IDs as standard |
|---|---|---:|---:|---:|---:|---:|---:|---|
| CPU | prose | 40.8 | 34.7 | 49.3 | 31.0 | -37.1% | 39.9% | no |
| CPU | code | 43.1 | 49.1 | 47.5 | 46.4 | -2.2% | 78.8% | no |
| Metal | prose | 55.4 | 47.8 | 59.0 | 45.5 | -22.9% | 41.7% | yes |
| Metal | code | 61.7 | 56.9 | 53.3 | 61.6 | +15.5% | 71.1% | yes |

![MTP decode results on two workloads](speculative.png)

MTP matched pristine llama.cpp in the same mode across both prompts and devices. On CPU the standard and speculative continuations first differed at generated tokens 19 and 28 (one-based). Metal preserved the entire token stream on both prompts in these tests. Each configuration used one warmed server, so variance between independent server launches is unknown.

With the matched FP16 vision projector, both builds correctly answered red and blue on both CPU and Metal (8/8). The control changes only the image. This establishes the end-to-end vision input, encoder, projection and language path. General VLM accuracy, video and OCR are unmeasured. The launcher and loopback HTTP tests also exercised text, image auto-selection, the embedded browser interface and error handling. [Image responses](vision.json) · [Launcher checks](launcher-checks.json)

## Same-host comparison with MLX

All three engines received identical input IDs from a repeated Japanese passage, verified against both tokenizers. Each engine generated 128 greedy tokens after 128, 1,024 and 4,096 input tokens with fresh state on each request. Three timed requests per length follow warmup. Each engine ran in a separate session, in stock, Mojo, then MLX order. Values are medians of each engine’s own prefill and decode timers. Our engine and llama.cpp use the same Q4_K_M file, full GPU offload and flash attention. MLX LM 0.32.2 uses MLX 0.32.5 and affine 4-bit weights with group size 64. Different quantizers can generate different continuations. [Exact passage and driver](../../experiments/context.py) · [All context samples](context.json) · [MLX checkpoint](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit/tree/5d894f8cc4ef3e6c88537bf3746ed262f549da6a)

| Engine | Input tokens | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| llama.cpp | 128 | 648.5 | 45.7 |
| Mojo | 128 | 535.2 | 38.8 |
| MLX LM | 128 | 367.0 | 58.8 |
| llama.cpp | 1,024 | 543.7 | 50.6 |
| Mojo | 1,024 | 355.2 | 33.9 |
| MLX LM | 1,024 | 805.5 | 69.7 |
| llama.cpp | 4,096 | 481.0 | 37.3 |
| Mojo | 4,096 | 478.3 | 35.1 |
| MLX LM | 4,096 | 708.5 | 62.0 |

![Prefill and decode across input lengths](context.png)

A separate 1,024-token check alternated engine order across four pairs of server launches, with two measured requests per process. All 16 requests produced the same 128 token IDs. Median decode across process medians was **36.1 tok/s** for llama.cpp and **37.1** for Mojo. The median paired difference was **+0.8%**, spanning **−17.2% to +42.0%**. Prefill measured **379.3** and **428.3 tok/s**, a paired **+11.1%**. Each engine won two of four rounds in both phases. This repeat does not establish a consistent Metal advantage for either GGUF build. [Alternating Metal results](context-recheck.json)

The standalone MLX LM synthetic benchmark also completed seven 128-in/128-out trials after warmup. Its mean was 974.5 prompt tok/s and 76.2 decode tok/s, with 0.684 GB peak memory as reported by MLX. MLX's memory counter and process RSS cover different allocations. [MLX raw output](mlx.txt)

## Published measurements

- An oMLX community submission for Qwen3.5-0.8B on a 10-core M4 with 16 GB reports **2,339 prompt / 154.4 decode tok/s** at 1K and **2,578 / 144.9** at 4K. It used a Japanese novel, MLX 4-bit weights, TurboQuant 4-bit KV cache and Qwen ANE prefill, with MTP off. Those settings and the source passage differ from our local recipe. [oMLX submission and settings](https://omlx.ai/benchmarks/performance/0zkpqp7c)
- On an **M4 Max Mac Studio**, the short-chat leaderboard reports cold decode of **421.0 tok/s** for MLX Swift 4-bit, **203.2** for llama.cpp Q4_K_M and **58.4** for Core ML INT8. The corresponding prompt rates were 847.8, 2,488.1 and 56.7 tok/s. The larger chip and differing artifact formats make these deployment references. [Benchmark author's leaderboard](https://github.com/john-rocky/apple-silicon-llm-bench/blob/main/LEADERBOARD.md)

## Runtime selection and remaining work

The saved calibration for the default Q4_K_M, four threads, 1,024-token context and 128-token output chose **Metal**, attention **auto** and MTP **off**. The best eligible Metal configuration averaged **2.71 s** and the best CPU configuration **4.07 s**. It times two requests per prompt for each mode and checks all generated IDs against standard decoding on the same device. Its ranking applies to this prose/code mix. A new model file, runtime build, output length, context, thread count or attention request invalidates the profile. [Calibration trials](calibration.jsonl)

Given the unlisted base name `HuggingFaceTB/SmolLM-135M-Instruct`, the launcher found the original publisher's Hub-declared Q8_0 derivative, resolved its revision, downloaded it and generated text on CPU through the normal chat command. The model answered “Paris” and continued past the requested one word. [Recorded source revision and response](hub-discovery.json)

Splitting the pinned Q4_K_M checkpoint across six real GGUF files preserved all 335 tensor records. The first shard alone lacked the MTP head. Inspecting the full set found it, and the sharded and single-file chat commands produced identical text with MTP enabled. [Sharded MTP check](shards.json)

Mojo owns the Qwen block order, shared dense SwiGLU and gate, NextN input projection, CPU RMSNorm and recurrent update, plus specialized packed AArch64 matvecs. GGUF parsing, tokenization, the attention and cache implementations, prompt GEMMs, sampling and spec verification, vision encoding and Metal shaders come from the pinned backend. Unsupported layouts fall back to that backend. The Mac proves graph reuse across CPU and Metal. NVIDIA, AMD, other CPU ISAs, long-context accuracy and arbitrary Hub architectures still need separate validation.

Build and reproduction commands are in the [project README](../../README.md).
