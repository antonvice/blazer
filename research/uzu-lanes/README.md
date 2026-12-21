# Reusing chat history and speeding up DeltaNet on M4

**Keep the second checkpoint. Leave the four-row Mojo scan opt-in.** The cache cut median paired first-token time by **27.0%** on a targeted set of follow-ups. The scan halved the measured recurrent stage, but lost to the previous worker on 21 of 30 complete requests. Neither worker consistently saved 10% against Uzu.

[How it works](METHOD.md) · [Protocol](protocol.md) · [Reproduce](REPRODUCE.md) · [Paired statistics](stats.json) · [Profile and cache data](screen-stats.json) · [File hashes](sha256.txt)

```bash
./qwen mirai --chat 64
./qwen mirai --prefill "Why is fog more common at sunrise?" 128
LAB_SCAN=1 ./qwen mirai --prefill "Why is fog more common at sunrise?" 128
```

The first command keeps the worker resident. Use `/reset` to clear history and `/exit` to quit. The Mirai path is experimental and accepts one sequence with up to 1,024 tokens including history and reserved reply. The scan is available on Apple M4 for `--prefill` and `--chat`. Leave `LAB_SCAN` unset for the original recurrence.

## The change that helped in conversation

Short exchanges can switch the projection kernel's floating-point rounding order. A single checkpoint then misses even when every earlier token matches. For example, at 71 → 101 → 135 input tokens, the 135-token prompt can resume at token 71. The worker now retains that earlier state until it becomes unnecessary. This costs up to roughly 59 MB of extra state per affected session. No extra model passes are needed.

![Four transcripts showing reused and recomputed history](history.png)

Four fixed conversations, six turns each and two orders give **40 follow-ups**. The replies were capped at eight tokens to repeatedly cross the boundary. These are repeated stress cases and do not estimate a typical user's cache hit rate.

| Follow-up measure | Previous cache | Two checkpoints, scan off |
|---|---:|---:|
| Turns with reuse | 6/40 | 26/40 |
| Reused prompt tokens out of 6,726 | 1,326 | 3,870 |
| Prompt tokens processed | 5,400 | 2,856 |
| Median time to first token | 976 ms | 532 ms |

In the [cache-only repeat](cache-only.jsonl), 29/40 follow-ups started faster. All 20 newly recovered turns improved, with a median paired first-token saving of 63.7%. The [separate run with the scan](threads.jsonl) saved 31.0% across all follow-ups. Both runs matched the previous worker's output IDs and state fingerprints. The two experiments were run at different times. Their difference does not isolate a scan effect.

## Thirty fresh requests against stock Uzu

We tested the same Mirai Qwen3.5-4B-S weights on a 32 GiB Apple M4. The [30 human prompts](sources.json) from [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) span six languages, 23–323 input tokens and 128–512 generated tokens. The prompts were checked against earlier manifests. Training overlap is unknown. Each question ran once per engine. Six groups of five used all six launch orders. The [18 launches](sessions.jsonl) did not overlap. The processes were warm and cross-request caching was disabled.

The **previous worker** is the exact earlier executable using layered prefill. The **scan** uses the new executable with `LAB_SCAN=1`. Since these requests had no session IDs, this trial does not measure the new chat cache. The previous worker is the measured control for the existing algorithm. We did not time a fourth arm with the rebuilt executable and scan off on these 30 questions.

![Both workers compared independently with Uzu on each prompt](requests.png)

Positive means time saved against Uzu, or faster generation in the rate rows. Each percentage is the median of within-question changes. The 95% intervals resample whole launch blocks. There are only six blocks.

| Against Uzu 0.7.5 | Previous worker | With scan |
|---|---:|---:|
| Complete HTTP request | +9.32% [5.93, 13.66] | +4.47% [1.83, 7.84] |
| Complete requests won | 29/30 | 24/30 |
| At least 10% saved | 13/30 | 7/30 |
| Equal token counts only | +9.67% (28/29) | +5.10% (23/29) |
| First-token clock | −12.08% [−20.93, −5.47] | −6.97% [−15.32, −1.86] |
| Estimated backend time | +7.84% [4.43, 11.99] | +2.47% [0.06, 6.50] |
| Estimated backend decode rate | +9.54% [4.86, 14.83] | +2.61% [0.91, 7.14] |
| Median process footprint after requests | 1.59 GB | 1.59 GB |

Stock Uzu's median process footprint was 3.01 GB. These are decimal physical footprint readings from the worker, excluding the lab HTTP adapter. They are not peak unified memory or the size of the weight file.

| Reply cap | Previous vs Uzu | Scan vs Uzu | Scan vs previous |
|---|---:|---:|---:|
| 128 | +12.59% | +3.09% | −8.29% |
| 256 | +5.93% | +7.82% | +0.84% |
| 512 | +9.45% | +1.96% | −4.43% |

Each cap used ten different questions. Treat differences between caps as descriptive. The [90 replies](chats.jsonl) matched by text hash for all 30 questions. The lab builds also matched prompt and reply IDs. Row 640 stopped early at 422 returned IDs, while Uzu counted the stop token as well. We kept this response in the primary result. See [the counting and clock details](METHOD.md#long-chat-comparison).

The median first-token clocks were 325 ms for the previous worker, 313 ms for the scan and 310 ms for Uzu. The [one-token probes](one.jsonl) show about 198 ms outside Uzu's first-token clock versus 2.5–2.6 ms for the lab adapter. A faster HTTP response can coexist with slower first-token inference. The backend estimate uses Uzu's rounded [log rates](server.log).

![Paired scan results with launch-block confidence intervals](intervals.png)

The scan saved 1.66% on first-token time against the previous worker, with a block interval of −14.79% to +11.33%. It took **3.68% longer** on complete requests (savings interval −8.29% to +1.66%). The generation kernels stayed fixed, yet the later token rate varied. We cannot attribute the entire difference to the scan. Taking a ratio of separate medians can even reverse the paired comparison. We use paired results for decisions.

## What changed inside the GPU

The [four-row Mojo kernel](../../experiments/trellis_scan.mojo) keeps recurrent state in lanes while processing tokens in order. It cut the measured recurrent stage by **50.7%** in the [width and vectorization screen](vector.log), winning 15/16. At 256 tokens this stage fell from 160 to 65 ms while the four packed projections still took 1,448 ms combined. Swizzling shared memory and pre-transposing activations failed to show repeatable gains. Those experiments remain in the [research patches](REPRODUCE.md#candidate-archive).

![Recurrent stage time by prompt length](recurrent.png)

The [forced replay](parity.jsonl) matched 744 snapshots across eight reference trajectories, including the 24 layers of FP32 recurrent state, convolution history, BF16-rounded logits and 736 forced greedy decisions. The [cache checks](cache-tests.jsonl) passed all 29 cases with 57 buffer fingerprints per case and produced identical results [in the other scan mode](dual-session.jsonl). The [limit tests](limits.json) accepted 1,022 input tokens plus two output tokens and rejected 1,023 plus two.

We also tested [MAX’s warp.sum](https://max.modular.com/api/mojo/max/gpu/primitives/warp/sum/) as a replacement for the Apple reduction. The [compiler and replay probe](reduction.log) shows eight AIR SIMD sums replaced by 40 shuffle calls. These are compiler IR counts, not hardware instruction counts. The FP32 state differed from the first recurrent layer on all eight inputs. One selected token changed (ethics, 760 → 1919). We kept the exact reduction. [Repeat the probe](reduction.sh).

## The next experiment

![GPU time by operator during prompt processing and later generation](stages.png)

The [diagnostic profile](stages.log) covers eight development inputs and 248 decode steps. The paired [run without timestamps](untimed-stages.jsonl) matched the [instrumented run](stages.jsonl). FFN gate/up and down used **56.1%** of summed encoder time in prefill and **46.0%** in generation. A separate encoder for each stage adds overhead.

For these long replies the previous worker spent just **3.0%** of aggregate wall time reaching the first token. Even a free first token with unchanged later work would have put only 18/30 previous-worker requests and 9/30 scan requests over the 10% threshold. Start with the packed gate/up projection, especially in one-token decode. Check numerical parity, then compare complete requests on fresh prompts. Keep the faster cache independent of that kernel work.

[Installed binaries](installed.sha256) · [CLI reset and reuse](chat.log) · [Worker and stock checksums](binaries.sha256) · [GPU sources and tests](../../experiments/trellis_scan.mojo)
