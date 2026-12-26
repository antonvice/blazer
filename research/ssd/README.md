# GGUF expert streaming on Apple M4

Use resident Metal when the model fits. This initial test used a small trained MoE and a deliberately restricted planning budget. The [Qwen4 follow-up](../qwen4-ssd/README.md) covers a checkpoint larger than physical memory, the revised predictor and streamed chat timings. The figures and prediction policy below refer to the original build.

## Run

Build with `./engine/build.sh --native`. Use the first shard for split GGUFs. These flags apply to `run`, `chat` and `serve` on the GGUF backend. The default path keeps its existing settings.

```bash
model=/path/to/moe.gguf
./blazer run --model "$model" --auto --context 8192 --explain
./blazer chat --model "$model" --auto --context 8192
./blazer serve --model "$model" --memory-mib 12000 --context 8192 --expert-stats
./blazer run --model "$model" --moe-cache-mib 4096 --ssd-experts --prefetch-experts 0 'What causes tides?'
```

| Option | Behavior |
|---|---|
| `--fit on` | Let the [pinned llama.cpp fork](../../engine/models.json) fit GPU layers. `off` requests full Metal placement on the GPU path. |
| `--cache-type-k q8_0 --cache-type-v q8_0` | Request quantized attention state. Explicit choices take priority and can change outputs. |
| `--cpu-moe` or `--n-cpu-moe N` | Keep routed weights on the host for all or the first N layers. |
| `--moe-cache-mib N` | Bound the Metal cache for host experts. Zero disables it. With `auto` alone the backend fits the cache. |
| `--moe-cache-cpu-share F` | Compute a fraction from 0 to 1 of eligible misses on CPU once the cache fills. |
| `--ssd-experts` | Read cache misses from the model files. Without a size this requests automatic cache sizing. |
| `--prefetch-experts N` | Zero disables prediction. A positive number up to eight forces speculative reads and enables streaming. |
| `--expert-stats` | Print per-request host cache statistics on stderr. This enables an expert cache and can change placement. |
| `--auto` or `--memory-mib N` | Use Blazer's planner. N narrows the budget in MiB and implies automatic planning. |

### How it works

1. [Mojo placement](../../engine/placement.mojo) reads [GGUF metadata and Mac memory counters](../../engine/memory.cpp). It leaves 1 GiB of estimated available RAM for macOS and reserves 512 MiB plus estimated recurrent state. The estimate includes shard sizes, a separate draft file if supplied, full-attention layers, KV heads and padded context. It tries F16 KV then Q8 where dimensions permit. For example, at 65,536 tokens on Qwen3.5-4B Q4_K_M, `--explain` estimated 2,048 MiB of F16 KV or 1,088 MiB of Q8 KV. These are planning values. Actual workspace, file caching, architecture-specific state and backend allocations can differ. There is no hard process limit.
2. When routed weights exceed the estimate, the planner reserves 64 MiB for staging and gives the remaining room to the Metal expert cache. The dense part must fit. Partial placement can be set manually. Blazer rejects partial placement when automatic spilling needs all routed layers.
3. The [backend changes](../../engine/experts.patch) extend the fork's parallel reader to macOS. Eight workers use positioned reads with `F_NOCACHE`, disabled file read-ahead and 32 page-aligned 2 MiB slots. Demand and speculative reads share the same buffers. The backend uploads from these buffers, tracks outstanding transfers and can fall back to the mapped weights. CPU misses and large prompt batches can still access mapped weights.
4. The fork retains experts by decayed frequency and recency. [Route counters](../../engine/expert_routes.h) live in one context across sequential requests. The [Mojo predictor](../../engine/graph.mojo) ranks previously seen, uncached experts in the next layer by frequency discounted by age. During single-token decode it [starts reads](../../engine/expert_ahead.inc) before the current layer finishes. Only actual router misses assign destinations. Matching source ranges can use staged data. Wrong guesses never allocate an expert slot. Outstanding reads must drain before the buffers are reused, so wrong predictions can add latency.
5. In streaming mode the planner samples 16 MiB from the model file. At 1,024 MiB/s or faster it tries one guess per layer if the cache cannot hold every expert. It pauses for the rest of the request if fewer than 25% of guessed bytes prove useful after at least 32 forecasts. These are provisional thresholds. Cached pages can inflate the file probe. Neither the probe nor the payload counters measure physical SSD bandwidth.

## M4 results

[Final runs](granite.csv) · [Earlier runs](initial.csv) · [Trained model checks](granite.json) · [Untrained fixture checks](fixture.json)

Granite 3.0 1B-A400M Instruct Q4_K_M, 512 context, 40-token output cap, greedy sampling, Q8 keys and values. A fresh CLI process ran each mode, then the order reversed. One engine was loaded at a time. Times include launch, model loading and generation. File caches were left intact. Both memory columns are means of the two process peaks from macOS `/usr/bin/time -l`.

| Final run | Forward (s) | Reverse (s) | Max RSS (MiB) | Peak footprint (MiB) |
|---|---:|---:|---:|---:|
| Resident Metal | 0.62 | 0.58 | 932.0 | 130.3 |
| Mapped expert cache | 1.38 | 1.32 | 1,307.2 | 508.9 |
| SSD on demand | 1.39 | 1.68 | 593.9 | 577.8 |
| SSD with two forced guesses | 1.65 | 1.53 | 593.5 | 577.8 |
| Automatic with 1,024 MiB budget | 1.48 | 1.60 | 592.8 | 576.0 |

The model is only 784 MiB, with 697 MiB of routed tensors. Each cached mode used a 348 MiB Metal cache. Streaming reduced peak RSS by 55% versus mapped experts and raised process footprint by 14%. RSS counts resident mappings. The footprint metric accounts for memory differently, including the allocated staging buffers. Avoid inferring system-wide memory savings from either measure alone. The initial resident run took 1.95 seconds versus 0.56 in reverse. Two passes over one prompt cannot establish a throughput ranking.

- All ten final replies matched byte for byte, including the resident baseline. The eight cached runs produced identical host routing traces. A separate automatic run without tracing or stats returned the same text. These checks do not establish full logit parity.
- The winter prompt produced 5,377 hits and 3,000 misses (64.2% hits). Demand streaming supplied 2,848,985,088 payload bytes. Forced prediction used 403,169,280 of 1,676,660,736 predicted bytes (24.0%). Automatic prediction paused after using 5,849,088 of 30,339,072 bytes (19.3%).
- Three independent HTTP requests with prompt caching disabled reused 0, 709 and 744 distinct layer/expert pairs from earlier requests. On first touch, 0, 211 and 233 were still resident. Requests one and three repeated the same prompt and returned identical token IDs.

`selections` counts routed IDs. `adjacent` counts consecutive observed token reuse within a request. `prior_request` and `retained` count distinct pairs. `hotN=id/count` reports cumulative popularity for layer N. Hits and misses count unique experts per host lookup, which can span multiple tokens. Bypassed batches, including prompts processed in batches above 32 tokens, are outside these counters. `early_bytes` includes all guesses ready by verification, even wrong ones. It does not prove GPU overlap. `direct_bytes` counts successful payload supplied to actual misses, excluding alignment and discarded guesses.

## Reproduce

Start in the checkout root after the native build. [The benchmark](granite.sh) checks the pinned file checksum, answers and routing traces. The [integration suite](check.mjs) uses Node.js and an ephemeral loopback server.

```bash
mkdir -p .cache/moe-io
curl -fL https://huggingface.co/bartowski/granite-3.0-1b-a400m-instruct-GGUF/resolve/0e1c3cecaa6e49ac0721be91ef441ec72eae62d4/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf -o .cache/moe-io/granite.gguf
bash research/ssd/granite.sh > .cache/moe-io/results.csv
node research/ssd/check.mjs --granite
bash experiments/test_local_models.sh
```

For a second architecture, [generate an untrained fixture](fixture.py) using Python with `gguf` and `numpy` and an existing `.cache/models/Qwen3.5-0.8B-Q4_K_M.gguf`. This exercises Qwen3.5 MoE routing only. It has no language quality significance.

```bash
python3 research/ssd/fixture.py
node research/ssd/check.mjs
```
