# How much time is a resident expert worth?

[Comparison](comparison.png) · [All pairs](paired.png) · [Architecture comparison](architectures.png) · [Model metrics](models.json) · [Timing pairs](pairs.csv.gz) · [Replay](screen.csv) · [Chat panel](chats.json) · [Request CSV](metrics.csv) · [Raw runs](requests.jsonl) · [Statistics](summary.json)

**Keep the current policy as default.** On 30 new chats the learned scheduler finished sooner 16 times. Its paired speed gain was 0.88%, with a descriptive 95% block bootstrap interval from −9.93% to +11.90%. Both Blazer builds completed every request sooner than the pinned stock reference.

![Median timings and memory across three engines](comparison.png)

| Median per chat | Stock llama.cpp | Current Blazer | Blazer with MLP |
|---|---:|---:|---:|
| Time to first token | 36.29 s | 3.97 s | 4.04 s |
| Decode | 4.27 tok/s | 5.92 tok/s | 6.04 tok/s |
| Complete request | 65.34 s | 26.36 s | 25.76 s |
| Peak physical footprint | 8.81 GiB | 8.63 GiB | 8.63 GiB |
| Peak RSS | 16.41 GiB | 8.72 GiB | 8.74 GiB |
| Process disk reads | 16.94 GiB | 13.29 GiB | 13.52 GiB |

The paired geometric mean whole-request speed relative to stock was 2.58× for current Blazer and 2.60× for scheduled Blazer. Most of that speed was already present. Stock encountered elevated memory pressure on 16 requests, Blazer on none. On the 14 normal-pressure triples these ratios were 2.61× and 2.52×. Excluding the first block that overlapped development work gave 2.55× and 2.61×. These are sensitivity checks on the same panel. File-backed mappings are part of RSS. The similar physical footprints do not support a claim that Blazer halves total memory use.

All 90 timed requests completed. Each engine processed 13,445 input tokens and generated 5,760 tokens. The 30 input hashes, visible answers and hashes of 5,744 streamed IDs per engine matched. Both Blazer builds produced identical route traces in all six blocks. Stock traces use different cache groups and batching. Inputs ranged from 216 to 2,245 tokens, four of them at least 1,024. This tests extended replies and several longer inputs. The separate [document sweep](../qwen4-context/README.md) extends to 16K.

![Paired changes in request speed](paired.png)

## What the MLP actually changed

The network scored 1,833,840 selections and raised 33,058 priorities. Single-token misses increased from 132,969 to 133,196. Their uploaded payload increased by 533 MiB. Summed single-token upload time nevertheless fell from 135.99 to 131.02 s. Prompt upload time moved from 99.90 to 99.87 s. Upload calls account for only 5.0 s of the 34.4 s difference in summed request time. Timing outside those calls also changed. That prevents attributing the entire difference to caching. Block-level paired speed ranged from −20.68% to +20.95%.

The next experiment should compare the saved reload cost of an incoming expert with the cost of evicting its specific victim, at the same queue depth. Freeze the rest of the runtime, measure the actual blocking interval and repeat in alternating order. A bigger network alone has little support in these results.

The [v0.2 capacity replay](../blazer/v0.2.md#why-memory-changes-the-optimization) tests how the opportunity changes with the expert budget. [Chart](capacity.png) · [30 chats at four cache sizes](capacity.csv) · [Replay code](capacity.py).

## Calibration

One label should measure the cost of an avoidable load on this machine. Expert reuse alone gives no information about that cost. We instrumented the SSD reader on an M4 MacBook Air with 32 GiB using the same [two Qwen4 35B A3B UD-Q4_K_XL shards](../qwen4-ssd/weights.sha256) and Metal weights as the benchmark.

- The [probe](pair.inc) runs after the required weights have loaded and before the next layer is submitted. For each single-token expert layer, it samples one of the eight verified active experts uniformly, then replays two uploads in pseudorandom order. Both replay the other verified misses into their original slots. One also loads the sampled expert. Both wait for the same backend. The difference in microseconds estimates how much time keeping this one expert would save on that upload. The forward pass still receives all selected weights. Predictive reads are disabled for calibration.
- Measurements include the worker queue, reads, copies and synchronization. They exclude attention, matrix multiplication, routing, and the future opportunity cost of an eviction. A repeated read can have different device behavior from its first read. The measured differences are real, but they cannot establish a whole-request improvement. We keep negative observations. Paired no-op overhead and concurrent reads can make the marginal difference noisy.
- The [compressed, headerless CSV](pairs.csv.gz) records chat index, layer, sampled expert, first arm (1 includes the sampled expert), observed miss count, time without and with the sampled expert in µs, then eight ordered router IDs. There are 30,408 pairs from the first eight [older chats](../qwen4-long/chats.json), each capped at 96 tokens. No text is a network feature. The median difference was 1.022 ms.
- The [trainer](train.py) assigns each observed time difference to the preceding use of that expert if it falls within 16 single-token layer visits in the same chat. A use without a repeat in the window has zero value. Since positive labels are observed at a one-in-eight sampling rate, we sample one in eight known zeros. We exclude the final 16 visits in each layer so the window is complete. We predict the value of the **next** reuse, without adding later reuses or intervening eviction costs.
- Six chats train the models (18,974 labels), one selects the architecture and epoch (3,152), one tests it (3,213). There is considerable within-chat correlation. These are small, conversation-level samples. Mean squared error uses signed deltas clipped to ±2.5 ms to limit outliers. The report includes mean absolute error against the original, unclipped values. The archived timing data and weights are enough to check the result without re-running Qwen.

## Architecture choice

![Architecture results](architectures.png)

The tiny MLP gets the last four inverse gaps, current router position, relative layer depth, average gap feature of co-selected experts and mean across the four gaps. Gaps are 8/(8 + token distance), with zero for missing history. The alternatives include linear regression, a diagonal state space model, a leaky integrate-and-fire network with surrogate gradients, a pooled message from the co-routed expert set, and a single-head transformer over four events. The sequence models also see earlier ranks. The graph model sees the current co-activated set. The [backoff n-gram](train.py) treats quantized gap and rank pairs as a small vocabulary, a separate retrospective baseline. It does not process chat text.

We froze the [81-parameter network](../../engine/time_net.mojo) chosen by validation. On the separate test chat, the transformer lowered RMSE by about a microsecond. This is not convincing evidence for a larger model. No Qwen expert IDs, vocabulary embeddings or prompt strings enter the MLP. An unseen model could still have different routing or different I/O costs. The runtime experiment is scoped to Qwen4 with eight selected experts and direct host reads. Cross-model transfer has not been demonstrated.

[ExpertFlow](https://github.com/expertflow-dac/expertflow#pretrained-predictor-weights) publishes model-specific routing predictors, including one for Qwen1.5 MoE. [MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) uses request-level activation history and cache management. Neither supplied a drop-in predictor of M4 upload milliseconds for this model. We trained locally from the timing pairs.

## What runs in Blazer

[Mojo](../../engine/graph.mojo) maintains per-layer gap history and evaluates eight SIMD hidden units per selection. The [reader](../../engine/expert_ahead.inc) resets this short history at request boundaries. Resident weights and the normal frequency tracker persist across a five-chat block. Predictions only influence priority after a verified lookup. The router, expert arithmetic, prefetch policy and KV settings are unchanged. The network adds no GPU dispatch or Python runtime.

In the [training replay](screen.py), strong additions to the existing frequency classes usually increased traffic. We chose the smallest single-token payload among the screened rules. With the MLP, the existing class has a lower bound of max(0, floor(2 × predicted ms − 0.1)), capped at class 7. This protects newcomers predicted to save at least 0.55 ms and leaves higher-priority residents alone. It moved single-token payload from 23.529 to 23.363 GiB and multi-token payload from 33.695 to 33.833 GiB. Replay is an estimate of traffic. It exactly reproduced the original required bytes for the calibration requests before testing alternative placements. The [compiled model check](check.py) compared 243,264 expert scores to the reference with maximum absolute error under 0.000001 ms.

## Benchmark design

The [30 new scenarios](chats.json) contain multilingual multi-turn conversations, code, planning, writing and document or data analysis. They are scripted, with longer examples containing generated tables and source inventories. These are independent histories with a single timed assistant response each. They are separate from the timing corpus. Each engine has 21 budgets of 128, six of 256 and three of 512 generated tokens. We allow normal stopping. A capped answer can end mid-sentence. The panel tests performance, not general answer quality.

[One local target server at a time](run.sh) runs five chats, exits and unloads before the next. Six blocks use all six permutations of the three engines. A separate four-token warm-up and server startup are excluded. The three binaries are stock Unsloth llama.cpp build 13146 at [963971fd8](https://github.com/unslothai/llama.cpp/commit/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a), the preserved current Blazer build, and Blazer with the MLP. One unrelated embedding server remained on the machine. The first two stock requests overlapped some local build and offline replay work. The Mac was not isolated from other apps. No Qwen workers overlapped.

All use the same GGUF, 4,096-token context, 512-token microbatch cap, 8,192 MiB expert budget, four CPU threads, one slot, F16 KV, Metal, flash attention, no prompt cache, greedy selection and thinking off. The [harness](../qwen4-ssd/run.mjs) supplies the same token IDs. Stock uses mapped reads, with its own large-batch handling. Blazer uses the existing SSD reader, grouped Metal banks, frequency-weighted prompt retention and adaptive decode read-ahead. The primary comparison is between the two Blazer builds. Stock is a configured reference, not a search for its fastest possible placement.

TTFT starts at the local pretokenized HTTP request and ends at its first streamed token. Decode divides the remaining generated tokens by the interval between first and last streamed token. Total time includes the complete stream. The [monitor](../qwen4-ssd/memory.cpp) samples process RSS and physical footprint about every 25 ms and system memory pressure about once per second. Disk counts are process-level read counters. Physical footprint is distinct from resident file mappings. Expert payload counts uploaded weight bytes. Hash checks for IDs refer to the IDs emitted by the stream, which can coalesce UTF-8 output.

[Analysis](report.mjs) gives per-chat medians, paired geometric mean speed ratios, and a descriptive 95% percentile interval enumerating all 46,656 resamples of six five-chat blocks. Speed is baseline time divided by candidate time, or candidate throughput divided by baseline throughput. Positive favors the candidate. One pass per configuration and six clusters leave substantial uncertainty. Output, timing and pressure differences are retained.

## Reproduction

Start with the [native build, pinned stock worker, model and memory monitor](../qwen4-ssd/README.md#reproduce). The current engine in this run was snapshotted before editing. For reproduction use a copy of the same native binaries with the scheduler disabled for the reference. Node, librsvg, NumPy and an MLX environment are used offline. The compiled inference worker uses Mojo and the existing native backend.

```bash
set -e
w=.cache/q4sched
d=research/qwen4-scheduler
mkdir -p "$w/current"
cp -a .cache/native/build/bin/. "$w/current/"
gzip -dc "$d/pairs.csv.gz" > "$w/train.csv"
.cache/bench001/lm/bin/python "$d/train.py" "$w/train.csv"
./engine/build.sh --native
.cache/max/bin/python "$d/check.py"
touch "$w/ready"
bash "$d/run.sh"
node "$d/report.mjs" --collect
node "$d/plot.mjs"
```

Use a fresh results directory for a new experiment. The runner resumes completed servers in the same directory. To measure new training pairs, use `calibrate.sh` after the native build with no benchmark running. This creates a diagnostic server, restores the uninstrumented build and captures the development chats. Its timings include the extra diagnostic work and are excluded from the benchmark. For a new calibration run `screen.py` uses the recorded probe trace and the trained weights. For archived results omit `--collect` and run just the last two commands. To opt in manually, set `BLAZER_TIME_NET=1` for a Qwen4 SSD worker using one slot. It is disabled by default.
