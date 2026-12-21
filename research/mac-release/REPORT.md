# Qwen3.5-0.8B Mac release

Start with `Qwen3.5-0.8B-Q4_K_M.gguf` (524.2 MiB). The pinned snapshot contains 21 text files, including BF16. On this 32 GiB Apple M4, 84/84 model, device and context combinations matched the pinned llama.cpp reference on the same device. The release uses `mapped-repack`. The reference is the unpatched Unsloth llama.cpp distribution at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. Mojo 1.2 builds the Qwen graph and selected CPU kernels. Both builds use the pinned backend’s Metal shaders.

```sh
python3 engine/launch.py --context 4096 --input-tokens 4064 --tokens 32 --weight-cache --serve
```

The loopback server listens at `127.0.0.1:8080`. Supply the conversation history to `/v1/chat/completions`. Replace `--serve` with `--explain` for the measurements behind the device choice. `--input-tokens` describes the expected workload for server setup. Each HTTP client supplies its own generation budget. [Launch and installation instructions](../../README.md) · [Weight revision, sizes and SHA-256s](weights.json)

## Choosing a context

Each window includes 32 generated tokens. The sweep used uncached inputs from a real documentation and code archive, four CPU threads, flash attention, and standard greedy decoding. The numerical check covers every generated ID and the full vocabulary and serialized recurrent state at two positions. Model TTFT starts with token IDs and a loaded model. The deployment threshold was 60 seconds to the first token.

| Q4_K_M | Largest tested window within 60 s | TTFT there | Decode there | Largest window verified | TTFT there |
|---|---:|---:|---:|---:|---:|
| CPU | 8,192 | 24.89 s | 49.9 tok/s | 65,536 | 658.7 s |
| Metal | 16,384 | 16.38 s | 71.5 tok/s | 65,536 | 164.7 s |

All 21 weights received a 96-input, 32-output smoke test on both devices. Q4_K_M, Q5_K_M, Q6_K and Q8_0 also ran at 1K, 4K, 8K, 16K and 32K. Q4_K_M received the extended sweep shown above. The model metadata specifies a 262,144-token training window. The measured recommendations apply to this machine, this output budget and the sampled lengths. [Full quant and device tables](MATRIX.md) · [Raw timing and memory measurements](measurements.csv) · [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)

At 32K on Metal, three independent Q4_K_M native runs took 123.4 s, 104.9 s, 86.9 s. 0/3 met the one-minute target. Use 16K on Metal for a one-minute first-token target. The live HTTP server also completed a 32K prompt in 45.4 seconds to first token, so the serving path and measurement conditions matter. The launcher reports the observed range for the 32K workload. [32K Metal repeats](q4-metal-32k.json)

![Prompt latency and generation throughput on M4](context.png)

## What changed against llama.cpp

A fresh six-pair check using the release launcher measured -5.67% median paired request time and -64.13% peak physical footprint against pristine llama.cpp. The project won 6/6 latency pairs. Both requests generated 64 tokens, one after 128 input tokens and one after 1,024. The six-run median totals were 9.81 s for llama.cpp and 9.11 s for the project. Median peak physical footprint was 770 versus 278 MiB, post-request RSS was 1,012 versus 993 MiB, and readiness took 1.19 versus 1.75 s. The percentages use within-pair changes. Every input and generated token hash matched. [Release CPU repeat](cpu-rebaseline.json) · [All six pairs](cpu-rebaseline-pairs.json)

On the earlier repeated Q4_K_M CPU workload, disk-backed repacking and the Mojo build completed two requests 8.1% sooner in the median paired comparison, winning six of six. Peak physical footprint fell 63.8%. Post-request RSS increased from 1,007 to 1,042 MiB, and populated-cache startup increased from 0.54 to 0.75 seconds. The CPU cache occupies about 497 MiB on disk for this GGUF. [Repeated CPU measurements](../efficiency/REPORT.md)

This release tested a 32 KiB weight panel for Q4_K prompt GEMM on ARM. The 1K diagnostic confirmed that the panel executed and that its late logits and recurrent state matched the reference. On the six alternating complete-request pairs, median time changed by -0.40%, with three wins in six pairs. The median peak physical change was +1.19%. The release uses the incumbent kernel. [Trial results](../research/q4-prefill-panel/result.json) · [Release decision](prefill-decision.json)

The context comparison below has one fresh process per build per cell, project first, after removing sleep-interrupted observations. The two six-pair CPU comparisons above quantify the repeated speed result. Peak physical footprint is the macOS charge to the process. Clean mapped pages still occupy system memory. [Time and RSS per engine](measurements.csv)

![Native Q4_K_M total model time and physical footprint relative to llama.cpp](q4-vs-llama.png)

The Mac entered sleep during `Q4_K_M-cpu-32768`. A fresh, awake pair produced matching output digests and the original numerical captures agreed. The published CPU time to first token at 32K is 204.4 s. [Power transition and repeat records](matrix-sleep.json)

## Local server and vision

| Check | CPU | Metal |
|---|---|---|
| Multi-turn recall | MANGO, TULIP | MANGO, TULIP |
| Two concurrent clients, compared with serial answers | matched, 1.298 s overlap | matched, 0.618 s overlap |
| Fresh request after cancelling a 600-token stream | matched in 0.69 s | matched in 0.22 s |
| 1,023 input tokens with one requested output, 1,024 window | HTTP 200 | HTTP 200 |
| 1,024 input tokens with one requested output, 1,024 window | HTTP 400 | HTTP 400 |
| 1,025 input tokens with one requested output, 1,024 window | HTTP 400 | HTTP 400 |
| Receipt order 7429 | 7429 | 7429 |
| Receipt order 1856 | 1856 | 1856 |

The server runs one slot. Overlap tests queue two independent HTTP conversations and compare the complete responses with serial controls. Document tests use the matched FP16 projector and two receipts with different order numbers. [CPU session record](sessions-cpu.json) · [Metal session record](sessions-MTL0.json) · [Receipt 7429](receipt-7429.png) · [Receipt 1856](receipt-1856.png)

| Live Q4_K_M streaming HTTP | Window | First token | First visible text | All 32 tokens | Decode | 32-token comparison |
|---|---:|---:|---:|---:|---:|---|
| CPU | 1,024 | 2.75 s | 2.75 s | 3.19 s | 70.8 tok/s | matched reference server |
| CPU | 8,192 | 29.19 s | 29.19 s | 29.71 s | 59.2 tok/s | matched native |
| Metal | 1,024 | 0.56 s | 0.56 s | 0.83 s | 118.0 tok/s | matched native |
| Metal | 16,384 | 16.16 s | 16.16 s | 16.53 s | 85.0 tok/s | matched native |
| Metal | 32,768 | 45.40 s | 45.40 s | 46.09 s | 45.2 tok/s | matched native |

These HTTP requests used the same prompt IDs as the native probe. HTTP timing starts before sending the request to a freshly loaded server. The native probe takes the largest raw logit, while the server applies its own completion settings. Rows that differed from native output were repeated against the unmodified server with the same prompt and sampling settings. [HTTP samples and output IDs](http-latency.json)

## Retrieval, MTP and device selection

- Q4_K_M CPU returned the codeword at 6/6 tested long lengths. The successful windows were 1,024, 4,096, 8,192, 16,384, 32,768, 65,536.
- Q4_K_M Metal returned the codeword at 6/6 tested long lengths. The successful windows were 1,024, 4,096, 8,192, 16,384, 32,768, 65,536.

Across the 84 raw completions the expected code appeared in 82. UD-Q2_K_XL missed it in the short test on both devices, with the same output as llama.cpp. This diagnostic checks one early codeword. Ranking quantization quality would require a broader evaluation. [Actual continuations for every verified cell](retrieval.json)

MTP is available with a compatible draft head. The release matrix uses MTP off. An earlier 48-token suite verified MTP against llama.cpp on Q4_K_M, Q4_0 and Q8_0 on both devices. In longer trials its CPU output could differ from ordinary greedy decoding. On Metal it sped up the tested code prompt and slowed down the prose prompt. [MTP results and acceptance rates](../inference/REPORT.md#multi-token-prediction-and-vision)

For 4,064 input tokens and 32 outputs, `--explain` chose Metal for all four primary quants. On IQ4_XS with 96 inputs and 32 outputs, it chose CPU with a populated weight cache (0.487 s on CPU and 0.552 s on Metal in the native sweep). On unmeasured lengths, `--calibrate` times the requested input and output budget. [Dispatch checks and measured alternatives](routing.json) · [32K explanation with observed range](routing-32k.json)

## Other M4 engines

At a 4,096-token window our Q4_K_M Metal probe emitted its first token in 2.65 seconds, then decoded 83.0 tok/s. A published 10-core M4 result reported 1.589 seconds and 144.9 tok/s with oMLX, MLX 4-bit weights, a Japanese novel, 4-bit KV and ANE prefill. That machine had 16 GB. The different inputs, quantization and accelerators prevent attributing this gap to the language or runtime alone. [oMLX submission](https://omlx.ai/benchmarks/performance/0zkpqp7c) · [Same-host MLX experiments](../inference/REPORT.md)
