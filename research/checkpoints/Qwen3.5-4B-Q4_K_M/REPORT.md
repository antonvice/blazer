# Qwen3.5-4B on the 32 GiB Apple M4

The 2.74 GB Q4_K_M checkpoint uses the same Mojo Qwen3.5 graph as the 0.8B release. The pinned model has 32 blocks and no integrated MTP head. Standard greedy decoding works with this file. The release launcher matches the 4B image projector by SHA-256 because both Hub snapshots use the same projector filename. [Pinned weights, projector and revisions](../../../engine/models.json)

A subsequent Metal run verified 8,160 input tokens plus 32 outputs, with matching full logits, recurrent state and generated IDs. The launcher includes that 8K measurement. The same study measures multi-turn prompt reuse and draft lookup on copied text. [Extended 4B experiments](../../prefix-study/REPORT.md)

Fresh streaming tests at 992 and 4,064 inputs measured an optional smaller prefill batch with rollback checkpoints disabled. The launcher can select this memory policy explicitly and report its measured peak footprint. [Fresh-prefill results](../../fresh-prefill/REPORT.md)

## Native inference against llama.cpp

The reference is the unmodified Unsloth llama.cpp build at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. Each pair runs the project and reference on the same device with identical weights, flash attention, four host threads and a real documentation/code prefix. The project CPU run uses the opt-in disk-backed weight cache. Metal uses full GPU offload and the pinned backend's shaders. The first-token clock starts at submission of token IDs to an already loaded model. Decode measures the next 31 tokens. [Environment, model and binary hashes](environment.json) · [Native probe](../../../experiments/release_probe.cpp)

The sweep covers this single quantization at 128, 1,024 and 4,096 total tokens. All 12 same-device pairs matched at every greedy step (384 generated token comparisons), as well as on both full FP32 vocabulary logit vectors and both serialized recurrent-state snapshots per pair. The training context in the file is 262,144 tokens. Verification in this series extends to 4,096.

| Input + output | Device | Pairs | Project first token | Reference first token | Project decode | Reference decode | Project peak physical | Reference peak physical |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 96 + 32 | CPU | 1 | 3.29 s | 2.93 s | 7.6 tok/s | 7.9 tok/s | 231 MiB | 2,860 MiB |
| 96 + 32 | Metal | 1 | 1.17 s | 0.48 s | 9.9 tok/s | 10.4 tok/s | 276 MiB | 299 MiB |
| 992 + 32 | CPU | 4 | 30.66 s | 29.99 s | 8.6 tok/s | 8.6 tok/s | 318 MiB | 2,942 MiB |
| 992 + 32 | Metal | 4 | 8.61 s | 8.80 s | 8.8 tok/s | 9.4 tok/s | 314 MiB | 331 MiB |
| 4,064 + 32 | CPU | 1 | 127.59 s | 125.14 s | 7.4 tok/s | 6.0 tok/s | 416 MiB | 3,043 MiB |
| 4,064 + 32 | Metal | 1 | 37.70 s | 32.77 s | 9.4 tok/s | 11.6 tok/s | 413 MiB | 435 MiB |

Cells with repeated measurements show medians. The launcher uses the median time to generate the full response at each measured shape. [Measured routing table](dispatch.json)

At the 1,024-token window, four pairs alternated which build ran first. On CPU, median paired model time was **3.3% longer** for the project, with one win in four pairs. On Metal, the project took **1.8% less** in the median pair, with three wins in four. One Metal pair took 23.7% longer. These measurements establish numerical equivalence and a CPU physical-footprint advantage. The latency evidence is too variable to establish a repeatable advantage for 4B.

At that window the median CPU peak physical footprint was **318 MiB for the project and 2,942 MiB for the reference**. Median end-of-probe RSS was **3,383 and 3,314 MiB**, respectively. macOS charges clean mapped weights differently from privately allocated weights. The full weight file and the CPU pack still use storage and mapped pages occupy memory.

The machine was in active use. At 17:15 EST on December 14, 2026, it was on AC power with Low Power Mode enabled and 13.1 GiB of system swap in use. macOS reported no thermal warning. These are the measured conditions for this series.

## Serving and vision

Both devices recalled the correct codeword across two separate chat histories. Two simultaneous HTTP clients received the same replies as their own sequential runs on a single serving slot. The server acknowledged stream cancellation, then served a fresh request in 2.16 s on CPU and 1.21 s on Metal. With a 1,024-token context and a one-token answer, both devices accepted 1,023 input tokens and returned HTTP 400 at 1,024 and 1,025.

The launcher's automatically selected 4B projector read the order numbers **7429** and **1856** correctly on both devices. These two synthetic receipts test basic document OCR. [CPU sessions](sessions-cpu.json) · [Metal sessions](sessions-MTL0.json) · [First receipt](receipt-7429.png) · [Second receipt](receipt-1856.png)

## Short requests across three models

Each server ran the same 19-token raw prompt and generated exactly 32 greedy tokens on three uncached requests after warmup. Request time is measured by the HTTP client. Decode speed and prompt evaluation time come from the server. Each table cell is a median.

| Model | Device | Complete request | Prompt evaluation | Decode | Exact-format checks |
|---|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | CPU | 0.141 s | 29 ms | 279.8 tok/s | 0/3 |
| SmolLM2-135M-Instruct | Metal | 0.113 s | 13 ms | 314.0 tok/s | 0/3 |
| Qwen3.5-0.8B | CPU | 1.044 s | 150 ms | 36.3 tok/s | 3/3 |
| Qwen3.5-0.8B | Metal | 0.467 s | 44 ms | 72.7 tok/s | 3/3 |
| Qwen3.5-4B | CPU | 4.233 s | 702 ms | 8.8 tok/s | 3/3 |
| Qwen3.5-4B | Metal | 3.225 s | 325 ms | 10.7 tok/s | 3/3 |

![Complete request latency and decode throughput on the M4](short-requests.png)

The separate chat checks asked for a number, an order code and a shipping/billing label. Both Qwens returned the exact requested strings on both devices. SmolLM2 gave the correct arithmetic result inside a sentence, included extra text around the order code and missed the routing label. These three examples support using 0.8B for short structured requests on this Mac. A wider task set is needed to compare the models' general capabilities. [Per-request IDs, times and chat replies](short-requests.json)

A public MLX 4-bit Qwen3.5-4B run reported **38.3 tok/s mean** on a 16 GB base M4. Its five warmed runs used a different prompt and up to 200 output tokens. The local 32-token Metal server measured **10.7 tok/s median**. Weight encoding, generation length, power settings and competing workload differ or are unknown, so this comparison identifies a performance gap to investigate. [Author's raw measurements](https://raw.githubusercontent.com/AayanHidol/qwen-m4-benchmark/main/benchmark_results.json) · [Author's measurement code](https://github.com/AayanHidol/qwen-m4-benchmark/blob/main/benchmark_qwen35.py)

## Choosing the kernel and device

With 128 input tokens, 32 output tokens and flash attention enabled, the live calibration measured **3.90 s on Metal**, **7.02 s on CPU** and **7.49 s on CPU with the optional packed matrix-vector kernel**. These are mean prompt-plus-decode times over two different prompts, each run twice. All three returned the reference greedy tokens on their own device. The launcher selected Metal. At 4,064 input tokens its independently measured table also selected Metal, at 41.0 s through the last output token versus 131.8 s on CPU. [Calibration alternatives](calibration-trials.json) · [4K launcher decision](routing.json)

A fresh 0.8B smoke test on CPU and Metal reproduced the prior release's input IDs, generated tokens and both logit/state snapshots. The fixed 0.8B autoresearch CPU workload also reproduced its historical input and output hashes. The live champion record carries the verified launcher digest with the same native binaries. [Regression checks](regression.json)

## Repeat locally

From the project root, prepare the pinned weights, build and native probes as described in the [README](../../../README.md). The following commands use separate result directories for a fresh run. The short-request and vision tests use Matplotlib and Pillow.

```sh
python3 experiments/qwen_checkpoint.py Qwen3.5-4B-Q4_K_M.gguf --output .cache/my-4b/native
python3 experiments/mac_sessions.py --model Qwen/Qwen3.5-4B --output .cache/my-4b/serving
python3 experiments/local_speed.py HuggingFaceTB/SmolLM2-135M-Instruct Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-4B --output .cache/my-4b/short-requests.json
```
