# Packed gate/up, vocabulary and GPU dispatch on the M4

**The previous worker saved 10.34% on the median request against Uzu. It cleared 10% on 16 of 30 chats.** The new combination saved 8.17% against Uzu and tied the previous worker on wins, 15–15. Neither passed the [predeclared consistency test](protocol.md). We kept the previous algorithm as the default.

[Experiment design](METHOD.md) · [Reproduce](REPRODUCE.md) · [Raw requests](chats.jsonl) · [Statistics](stats.json) · [GPU analysis](analysis.json) · [Checksums](sha256.txt)

## What was tested

One 32 GiB MacBook Air M4 ran the same Mirai Qwen3.5-4B-S conversion on three workers. The previous worker is the [earlier installed binary](../uzu-lanes/installed.sha256) with the original recurrent path. The candidate changes the packed Mojo projection kernels, vocabulary scheduling and timing of Metal submissions. Stock Uzu 0.7.5 used its unmodified release server. All three were warm, with cross-request reuse disabled.

The [30 new human questions](sources.json) come from [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1). They cover seven languages and 19–142 input tokens. Earlier research manifests were checked for matching message IDs and text hashes. Training overlap is unknown. The [36 processes](sessions.jsonl) never overlapped. All six engine orders ran twice. The trial took 29 minutes 41 seconds, including warm-ups and [90 one-token probes](one.jsonl).

All **30 response texts matched byte for byte**. Every reply reached its cap. Each engine returned 8,960 tokens. The lab workers matched both input and output token IDs. Stock's API returned counts and text. The [separate forced replay](parity.jsonl) matched Uzu at 744 snapshots on eight trajectories, including all 24 recurrent layers, convolution history, BF16-rounded logits and 736 greedy decisions. The [cache](cache-tests.jsonl) and [context boundary](limits.json) tests passed.

![Paired time savings by chat and reply cap](requests.png)

## The 10% test

Each figure is the median of the paired time savings for the same question. Positive means less time. The confidence intervals use 10,000 bootstrap draws, resampling either individual questions or whole launch blocks.

| Full HTTP request | Wins | At least 10% saved | Median saved | 95% by question | 95% by block |
|---|---:|---:|---:|---:|---:|
| Previous vs Uzu | 28/30 | 16/30 | +10.34% | +8.53 to +11.54% | +9.62 to +10.96% |
| Candidate vs Uzu | 26/30 | 12/30 | +8.17% | +7.16 to +12.05% | +6.23 to +11.73% |
| Candidate vs previous | 15/30 | 4/30 | −1.04% | −3.65 to +3.40% | −3.81 to +3.40% |

| Reply cap, ten chats each | Previous vs Uzu | Candidate vs Uzu | Candidate vs previous |
|---|---:|---:|---:|
| 128 | +12.03% | +7.74% | −5.30% |
| 256 | +7.59% | +11.70% | +1.85% |
| 512 | +9.75% | +8.84% | −0.64% |

The previous worker met the minimum count, but both lower confidence bounds fell below 10%, as did two cap medians. Each cap used different prompts. The candidate won 11/12 blocks against Uzu. Removing any single block left its median savings between 8.06% and 9.65%. Against the previous worker that range crossed zero. The **new code has no established whole-request advantage** on this workload.

![Paired changes and intervals](intervals.png)

## Separating model work from serving

![Worker medians across the 30 questions](engines.png)

The Uzu one-token probes spent a median **207 ms** outside its backend first-token clock. The lab adapter spent about **3 ms**. Uzu had the lowest median backend time to first token (235 ms vs 261 ms previous and 262 ms candidate). One-token HTTP requests went the other way. The worker clocks have different boundaries. Ratios of separate medians also differ from medians of paired ratios.

| Estimated backend comparison with Uzu | Previous | Candidate |
|---|---:|---:|
| Time saved through last token | +9.11% | +7.43% |
| Decode throughput change | +10.14% | +7.99% |
| Process footprint after request | 1.58 GB | 1.58 GB |

The [stock log](server.log) reports rounded times and rates. Its median physical footprint was 3.00 GB. The lab worker figure excludes the Node adapter. These measurements do not represent peak unified memory. The lab workers spent about 2% of total request time reaching the first token on this set.

## What the GPU experiments showed

![Short calibration and the separate complete-request comparison](experiments.png)

* **Gate/up.** The wide unpack saved 8.3% and 8.5% on 4/6 and 4/7 gate/up in the [third microbenchmark](sweep3-stats.json). The measured 2/6 improvement with half activation storage faded from 16.4% to 1.0% across sweeps. On six separate development questions, the diagnostic median for the entire gate/up stage was 13.34 ms previous and 13.31 ms candidate.
* **Vocabulary.** Two SIMD groups per threadgroup looked promising in calibration. The full 248,320-row head took 6.26 vs 6.34 ms in the separate [previous](prior.log) and [candidate](lab.log) stage runs. A vocabulary speedup remains unproven.
* **Dispatch.** Both final workers issued 452 dispatches per generated step. Starting the first two layers early reduced the worker time outside recorded GPU spans on **30/30** chats, saving a median paired 0.96 ms per output token. The GPU span grew by a median paired 1.15 ms per token. These medians summarize different distributions and do not add directly. The clocks alone cannot assign that change to one specific kernel.

![Five dispatch schedules, repeated in reverse order](dispatch.png)

A [follow-up test](cut.patch) isolated the split on the six development questions. We rotated which layer submitted first at each token, then [reversed the phase order](reverse.log). With per-stage timing off, the median gap for the two-layer split was 0.9 µs on the [first pass](cut.log) and 0.7 µs in reverse. The per-stage profiler showed 535 µs. Its separate encoders alter the timing substantially. Both passes still saved about 0.9 ms outside the two buffers.

Submitting after just one layer won 109 of 186 matched token positions in each pass, saving a median 5.18% and 2.33% in step time. The positions are correlated within six prompts. These measurements use the candidate's kernels and do not establish complete-request gains. The one-layer version stays in the diagnostic patch.

**Next experiment.** Keep the previous projection kernels and test just the earlier submission on a new set of complete requests. The strongest evidence from this round is less time outside GPU work. Changing multiple projections simultaneously obscured its effect on the whole request.

## Local use

```bash
./qwen mirai --chat 64
LAB_FAST_DECODE=1 ./qwen mirai --chat 64
LAB_FAST_DECODE=1 ./qwen mirai --prefill "Explain why fog forms overnight." 128
```

The first invocation uses the existing algorithm. The other two opt into the candidate on Apple M4. Keep total input, history and reserved reply within 1,024 tokens. The rebuilt worker was [installed locally](installed.sha256) after the comparison. The actual timed previous executable is archived separately in the [trial manifest](binaries.sha256). The [default](old-chat.log) and [opt-in](fast-chat.log) CLI checks matched the earlier transcript, including cache reuse and reset. GGUF serving is unchanged.
