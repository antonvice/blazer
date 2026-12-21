# Qwen3.5-4B on Apple M4 with early MTP calibration

The current CLI uses [delayed calibration](late/README.md). The measurements below describe the first version and the GPU kernels shared by both versions.

**Keep this mode opt-in.** The Mojo worker decoded faster than stock MLX-LM on 21 of 30 new long chats, with a median paired gain of 1.4%. Four chats cleared 10%. At the 512-token cap the two engines split the wins evenly. The first token arrived in a median 472 ms for Mojo and 466 ms for stock.

```bash
LAB_MLX=.cache/bench001/mlx4 .cache/affine-smart/worker "$PWD" "Describe how a heat pump works." 256
```

This is a greedy, single-request worker for MLX group-64 4-bit Qwen3.5-4B with a separate trained BF16 MTP block. The prompt and output share a 1,024-token limit. The ordinary `./qwen mlx` and previous `./qwen mlx --mtp` remain available.

[Method and commands](REPRODUCE.md) · [Timing records](chats.jsonl) · [Statistics](stats.json) · [Prompt manifest](sources.json) · [Mojo GPU kernels](../../experiments/affine_smart.mojo) · [Mojo shutdown policy](../../experiments/affine_policy.mojo)

![Decode speed at each output cap and time to first token](throughput.png)

## Matched prompts

| Output cap | Mojo tok/s | MLX-LM tok/s | Paired decode gain | Faster decode | Reply time saved at equal length |
|---|---:|---:|---:|---:|---:|
| 128 | 19.12 | 17.43 | +8.5% | 8/10 | +5.5% on 10 |
| 256 | 18.25 | 17.87 | +1.7% | 8/10 | +1.5% on 10 |
| 512 | 17.51 | 17.59 | −0.3% | 5/10 | −1.7% on 8 |
| All | 18.21 | 17.61 | +1.4% | 21/30 | +1.5% on 28 |

Rates are independent medians. Paired changes take the median after computing a ratio for each matching prompt. The 95% block bootstrap interval for median decode gain was +0.3% to +4.6%. The gain was +1.1% when stock ran first and +3.0% when Mojo ran first. On the 28 equal-length pairs Mojo completed 19 sooner, with a median time saving of 1.5% and interval of +0.5% to +5.2%. First-token latency had no clear advantage. Its paired time saving was −2.9% with interval −6.6% to +0.9%.

Inputs matched by token digest on every pair. Of the 30 pairs, two had unequal output lengths, 442 vs 446 and 512 vs 418 (Mojo vs stock). Only three were identical continuations. The benchmark measures generation speed. Open-ended answer quality and numerical parity with stock MLX remain unproven.

## What adaptive shutdown did

![Per-chat decode speeds and the point where each request switched to ordinary decoding](chats.png)

The target accepted 376 of 568 proposals (66.2%). Every chat eventually switched to ordinary decoding. The median switch was at token 31, with a range of 13 to 135. Of 8,890 generated tokens, 7,826 (88.0%) came after shutdown. That limits how much of the observed speed can be credited to speculation.

The initial estimate was optimistic. For the 22 full-length single-chunk replies, the median of the initial three-step estimates was 29.6 ms per ordinary token. The median estimated cost of later ordinary tokens was 56.4 ms. The latter includes residual host work. Measuring a fresh ordinary step before a costly shutdown decision is a candidate for a future controlled test.

## GPU costs

![Before and after timings for the recurrent layers and vocabulary projection](operators.png)

The [controlled test](probe.jsonl) used 20 pairs per case in alternating order, with real weights and deterministic synthetic activations. Both state destinations remain allocated. The Mojo delta kernel keeps the first result in registers to compute the second, and the convolution helper writes both histories directly. This removes 24 explicit copy dispatches per verification, totaling 51 MiB of state. Metal allocation stayed at 2.81 GB in the [launch log](progress.log).

| Timed operation | Previous median | New median | Median time saved per pair | Wins |
|---|---:|---:|---:|---:|
| Recurrent work across 24 layers | 5.433 ms | 2.832 ms | 38.1% | 17/20 |
| Draft projection with 32,774 rows | 3.611 ms | 0.560 ms | 85.4% | 20/20 |
| Draft projection with 40,962 rows | 3.595 ms | 0.623 ms | 82.7% | 20/20 |

The median final shortlist had 32,817 rows. The draft GPU kernel reads selected rows from the same quantized target weights. The full verifier still considers all 248,320 tokens. Both isolated shortlist checks matched the selected full-head logits and the corresponding restricted argmax. The [forced replay](replay.json) matched ordinary Mojo byte for byte through 32 full logit and normalized hidden rows and 16 committed states with eight deliberate rejections. [Boundary cases](edges.jsonl) covered small outputs, prefill chunk boundaries, context overflow and invalid requests.

## How the pause affected the comparison

The Mac ran in Low Power Mode. The 30 benchmark processes ran sequentially across 39 distinct OpenAssistant prompts. We retained all 78 measured requests. Each test worker exited before the other loaded. One unrelated, low-CPU llama-server process was still present at resume. This was a shared machine.

The first six pairs preceded a user-requested pause during high load. Before seeing resumed timings we planned six extra long pairs in the same frozen order. The primary set uses only the 30 long pairs measured after the pause, across seven languages and 33–89 input tokens. The [one-minute load average](load.jsonl) had a median of 1.70 in that session, down from 276.94 in the initial sample. The original 30 qualifying pairs including the first six also gave +1.4% paired decode gain and 21 wins, with a wider interval of +0.3% to +8.3%. The two sets share 24 pairs.

Three other prompts ended at 92, 60 and 49 tokens for both engines. Their timings remain in the data. The next reserved prompts filled their places without filtering on performance. Startup, warmup and interprocess communication are excluded.

## Does shutdown help?

This separate [three-way replay](check.jsonl) measured the same prompts with the same weights in one worker. Each policy got fresh state, and the order rotated. Each continuation exactly matched the corresponding adaptive benchmark output. A single trial per mode is diagnostic.

| Output tokens | Ordinary tok/s | Always-on MTP tok/s | Adaptive tok/s | Adaptive shutdown |
|---:|---:|---:|---:|---:|
| 128 | 14.44 | 22.25 | 18.48 | 28 |
| 256 | 18.31 | 21.70 | 17.54 | 28 |
| 442 | 17.85 | 20.39 | 20.98 | Stayed on |

The eager policy cut off two runs that were faster with MTP left on. The [delayed variant](late/worker.patch) starts the same three-step price measurement after 16 verification passes. On a [repeat of the three controls](late/check.jsonl) it kept speculating throughout all three and preserved all 826 output tokens in each mode. Absolute rates changed substantially between control runs, so they cannot isolate a speed gain from changing the calibration point.
