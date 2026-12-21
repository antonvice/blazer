# Qwen3.5-0.8B on Apple M4

Release weights come from `unsloth/Qwen3.5-0.8B-MTP-GGUF@cf8a611f6ed2c2060046219a19f12cd3d5ecd67c`. The default file is `Qwen3.5-0.8B-Q4_K_M.gguf`. All tests use one sequence, four CPU threads, flash attention on and MTP off. CPU uses verified file-backed weights. [Pinned files and digests](weights.json) · [Per-engine timings and memory](measurements.csv)

## Choosing a configuration

Each context budget includes 32 generated tokens. A 32,768-token window therefore consumes 32,736 actual input tokens. The two-device comparison below uses the time to produce all 32 tokens. It applies to a loaded model with pretokenized input.

| Quant | Context | CPU TTFT | Metal TTFT | CPU decode | Metal decode | CPU / Metal peak MiB | Faster for 32 output tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| Q4_K_M | 1,024 | 2.00 | 0.55 | 100.9 | 85.1 | 214 / 222 | Metal |
| Q4_K_M | 4,096 | 12.6 | 2.65 | 54.3 | 83.0 | 236 / 266 | Metal |
| Q4_K_M | 8,192 | 24.9 | 5.71 | 49.9 | 93.4 | 291 / 320 | Metal |
| Q4_K_M | 16,384 | 73.0 | 16.4 | 42.9 | 71.5 | 387 / 436 | Metal |
| Q4_K_M | 32,768 | 204.4 | 123.4 | 29.3 | 22.2 | 609 / 652 | Metal |
| Q4_K_M | 65,536 | 658.7 | 164.7 | 16.9 | 29.1 | 1029 / 1130 | Metal |
| Q5_K_M | 1,024 | 2.31 | 0.64 | 92.0 | 95.4 | 199 / 221 | Metal |
| Q5_K_M | 4,096 | 11.8 | 2.49 | 65.7 | 76.1 | 233 / 264 | Metal |
| Q5_K_M | 8,192 | 28.7 | 6.08 | 61.3 | 89.5 | 282 / 319 | Metal |
| Q5_K_M | 16,384 | 87.0 | 17.2 | 39.7 | 68.8 | 389 / 437 | Metal |
| Q5_K_M | 32,768 | 448.4 | 73.6 | 8.0 | 53.4 | 613 / 672 | Metal |
| Q6_K | 1,024 | 2.68 | 0.54 | 86.8 | 105.9 | 199 / 219 | Metal |
| Q6_K | 4,096 | 11.5 | 2.52 | 71.0 | 98.7 | 235 / 262 | Metal |
| Q6_K | 8,192 | 27.4 | 6.07 | 57.5 | 80.5 | 291 / 319 | Metal |
| Q6_K | 16,384 | 82.5 | 18.7 | 30.6 | 66.0 | 387 / 433 | Metal |
| Q6_K | 32,768 | 186.0 | 46.1 | 28.5 | 49.4 | 607 / 667 | Metal |
| Q8_0 | 1,024 | 1.77 | 0.52 | 75.7 | 90.1 | 200 / 222 | Metal |
| Q8_0 | 4,096 | 8.22 | 2.43 | 62.6 | 76.4 | 232 / 263 | Metal |
| Q8_0 | 8,192 | 21.3 | 6.09 | 50.8 | 72.2 | 289 / 321 | Metal |
| Q8_0 | 16,384 | 67.4 | 19.0 | 35.5 | 60.0 | 394 / 438 | Metal |
| Q8_0 | 32,768 | 207.0 | 47.8 | 18.2 | 46.7 | 613 / 668 | Metal |

TTFT is seconds from submitting token IDs to the first greedy ID, with model load, tokenization, HTTP and diagnostic state copies timed separately or excluded. Decode is tokens per second for the subsequent 31 steps. Peak physical footprint includes process start and diagnostic captures. RSS after generation is also in the CSV. Each cell ran the project once, then the unmodified reference once. Host load and run order can affect the timings.

![Prompt latency and decode throughput](context.png)

## Practical Q4_K_M context

- cpu: largest tested window within 60 seconds to first token is 8,192. Largest numerically verified window is 65,536. First measured over budget: 16384.
- MTL0: largest tested window within 60 seconds to first token is 16,384. Largest numerically verified window is 65,536. First measured over budget: 32768.

Q4_K_M at 32K on Metal took 123.4 s, 104.9 s, 86.9 s across 3 fresh runs. 0 met the one-minute target. The table shows the original run. The open markers at 32K on the context chart show the repeats. The launcher uses the observation with median total generation time. [Repeated measurements](q4-metal-32k.json)

The sweep tested through 65,536 on each device, then doubled while within the interactive time budget and the checkpoint’s native 262,144-token window. The interactive cutoff is an explicit deployment choice. A time-budget crossing leaves higher capacity untested.

## Full inventory

| Text GGUF | MiB | CPU | Metal |
|---|---:|---|---|
| BF16 | 1486 | exact | exact |
| IQ4_NL | 511 | exact | exact |
| IQ4_XS | 500 | exact | exact |
| Q3_K_M | 462 | exact | exact |
| Q3_K_S | 432 | exact | exact |
| Q4_0 | 497 | exact | exact |
| Q4_1 | 525 | exact | exact |
| Q4_K_M | 524 | exact | exact |
| Q4_K_S | 500 | exact | exact |
| Q5_K_M | 573 | exact | exact |
| Q5_K_S | 558 | exact | exact |
| Q6_K | 628 | exact | exact |
| Q8_0 | 795 | exact | exact |
| UD-IQ2_M | 390 | exact | exact |
| UD-IQ3_XXS | 409 | exact | exact |
| UD-Q2_K_XL | 434 | exact | exact |
| UD-Q3_K_XL | 485 | exact | exact |
| UD-Q4_K_XL | 546 | exact | exact |
| UD-Q5_K_XL | 586 | exact | exact |
| UD-Q6_K_XL | 754 | exact | exact |
| UD-Q8_K_XL | 1149 | exact | exact |

Every cell compares input IDs, all generated IDs, full-vocabulary FP32 logits and serialized recurrent state after the prompt and at the final measured generation position, against pinned llama.cpp on the same device. The inputs are different-length prefixes of real documentation and source files from the pinned llama.cpp tree with a retrieval question appended. Equality measures implementation correctness on these inputs. This suite does not score long-context comprehension or quality relative to BF16.

[Numerical captures and binary hashes](matrix) · [Release test driver](../../experiments/mac_matrix.py)
