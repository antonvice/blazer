# One-layer GPU submission with the original Mojo projections

**Keep one command buffer as the default.** Sending the first layer ahead of the other 31 beat stock Uzu on 29 of 30 chats. It saved at least 10% on only 10 and beat our existing schedule on 13. Both lab schedules missed the [predeclared 10% test](protocol.md).

[Method](METHOD.md) · [Reproduce](REPRODUCE.md) · [Questions](sources.json) · [Raw times](chats.jsonl) · [Statistics](stats.json) · [GPU analysis](analysis.json) · [Checksums](sha256.txt)

![Time saved on all 30 questions by reply cap](requests.png)

## Full replies on the M4

We timed complete, warm loopback HTTP requests on one 32 GiB Apple M4 with the same Mirai Qwen3.5-4B-S weights. The previous worker used the installed executable with one Metal command buffer per decode step. The new worker submitted after the first layer, encoded the remaining layers on the CPU while the GPU could start, then waited once. Both used the [same Mojo kernels](../uzu-pulse/libraries.sha256), including the previous gate/up and vocabulary projections. The third engine was stock Uzu 0.7.5.

The [36 launches](sessions.jsonl) ran sequentially over 28 minutes 27 seconds. Each order ran twice. The trial included 90 complete requests and 90 separate [one-token requests](one.jsonl), with one warm-up per launch and no cross-request cache hits. The trial excludes load time. These numbers cover one machine, one model conversion, 1,024 total context tokens and batch one.

| Complete HTTP request | Wins | Saved ≥10% | Median time saved | 95% by question | 95% by launch block |
|---|---:|---:|---:|---:|---:|
| One buffer vs Uzu | 25/30 | 15/30 | +9.33% | +3.05 to +13.65% | +3.50 to +13.73% |
| After layer 1 vs Uzu | 29/30 | 10/30 | +7.75% | +5.89 to +10.02% | +5.57 to +8.71% |
| After layer 1 vs one buffer | 13/30 | 2/30 | −0.10% | −3.15 to +0.29% | −6.54 to +1.30% |

| Reply cap | One buffer vs Uzu | After layer 1 vs Uzu | After layer 1 vs one buffer |
|---|---:|---:|---:|
| 128 | +12.40% | +11.47% | −0.74% |
| 256 | +13.01% | +8.55% | +0.18% |
| 512 | +6.97% | +6.03% | −0.89% |

For each question we measured the fraction of reference time saved. Each table entry is a median of paired differences, so subtracting the two Uzu columns will not give the direct comparison. The ten questions differ across caps. Both bootstrap intervals use 10,000 resamples. Removing any single block left early submission's median saving against Uzu between 7.60% and 7.86%. It won all 12 blocks against Uzu and six against the existing worker.

![Uncertainty by question and by launch block](intervals.png)

## Same work and output checks

The [30 human OpenAssistant questions](https://huggingface.co/datasets/OpenAssistant/oasst1) covered eight languages and 20–120 prompt tokens. We excluded exact text hashes and message IDs from earlier research manifests. Training overlap is unknown. Every answer reached its cap, for 8,960 output tokens per engine.

* Both lab workers matched input and generated IDs on every full reply and one-token probe. Uzu returns text and counts. The text matched byte for byte on 28/30, with trailing whitespace differences on questions 447 and 1458. All 30 matched after trimming trailing whitespace. Restricting the comparison to exact text matches left 27/28 wins and 7.63% median time saved against stock.
* [Forced replay](parity.jsonl) on eight instrumented Uzu trajectories matched at 744 snapshots across convolution history, recurrent state and BF16-rounded logits. All 736 greedy decisions matched. [Cache](cache-tests.jsonl), [context boundary](limits.json) and [split placement](edges.jsonl) tests also passed.
* [Recorded split counts](chats.jsonl) confirm 8,930 early submissions on the full replies and zero on the one-token probes. Each prompt yielded the first token without an early submission.

## Serving overhead

![Medians for individual engines](engines.png)

The internal first-token clocks had medians of 248 ms with one buffer, 286 ms with early submission and 275 ms for Uzu. The schedule starts after the first token. There was no reliable first-token improvement. On one-token probes the median elapsed time **outside** that clock was 2.1 ms, 2.3 ms and 204.6 ms respectively. The servers have different timing boundaries.

| Estimated backend comparison with Uzu | One buffer | After layer 1 |
|---|---:|---:|
| Time saved through last token | +8.07% | +6.92% |
| Decode throughput change | +9.40% | +7.90% |

We inferred Uzu backend times from [rounded stock log values](server.log). These estimates separate serving from generation approximately. Median physical footprint after requests was 1.58 GB for either lab worker and 3.00 GB for Uzu. Lab memory excludes the Node adapter. The samples do not measure peak memory.

## What happened inside the worker

![Distribution of paired time changes and schedule repeats](dispatch.png)

The median per-request gap between the two buffers was 2.68 µs per split. Moving submission forward reduced time outside the buffers on 26/30 questions. The median paired saving there was 0.38 ms per token. Inside the buffers we lost a median paired 0.60 ms per token. The buffer clocks include more than arithmetic, and we cannot attribute the increase to a specific kernel or rule out clock variation across launches.

Across all 8,960 returned tokens the worker saved 5.27 s outside buffers and spent an extra 13.12 s inside them. Another 0.01 s went to the HTTP adapter. The total was **7.86 s longer** than the previous worker across the 30 requests. These totals weight longer responses more heavily than the paired median.

### Same executable, three schedules

We also ran [108 requests](schedule.jsonl) in 18 sequential launches of the same binary. Each of the six development questions ran six times per schedule, with identical prompt and output IDs and 32 output tokens each.

| First submission | Paired worker time saved vs one buffer | Wins | Blocks won | After first token |
|---|---:|---:|---:|---:|
| Layer 1 | +0.95% | 21/36 | 4/6 | +1.04% |
| Layer 2 | +1.61% | 22/36 | 4/6 | +3.64% |

These tests show why a short timing run can mislead. Even with the same executable the two-layer block medians spanned −16.46% to +14.59%. The repeated questions are a diagnostic, and the 30 fresh questions tested only the one-layer change.

### What to optimize next

![How many requests meet each time saving threshold under a fixed GPU cost](targets.png)

Only **2.26%** of a typical previous request was worker time outside the GPU buffers. In an optimistic calculation we removed all of that time, even tokenization, leaving GPU and adapter costs unchanged. The median then reached 11.06%, yet **only 15/30** requests reached 10%. The two middle observations were 9.65% and 12.46%. For the 15 misses the remaining shortfall was a median 3.32 ms per returned token. This is a hypothetical calculation.

The next experiment should reduce time **inside** the GPU buffers. Start with the [previous packed gate/up profile](../uzu-pulse/README.md#what-the-gpu-experiments-showed), keep the one-buffer schedule, and isolate the highest-cost matrix shape before changing the vocabulary path. Keep requiring a benefit on complete requests.

## Try it

The [installed worker](installed.sha256) supports these M4 schedules. Leave `LAB_FAST_DECODE` unset for the original projections. A fresh process reads the selection at startup.

```bash
./qwen mirai --chat 64
LAB_SUBMIT_AFTER=1 ./qwen mirai --chat 64
LAB_SUBMIT_AFTER=2 ./qwen mirai --prefill 'What is the capital of France?' 8
```

Explicit `0` keeps one buffer. Without a schedule override the separate `LAB_FAST_DECODE=1` experiment still submits after two layers. The [default](default-chat.log), [one-layer](early-chat.log) and [experimental projection](fast-chat.log) CLI checks each passed prefill, history reuse and reset with the previous output text.
