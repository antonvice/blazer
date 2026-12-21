# Eight-row Mojo decode versus Uzu on Apple M4

**28 of 30 chats finished sooner. Median paired time saved was 6.89%. Eleven chats cleared 10%.** We saw a repeatable lead within this run across all 12 launch blocks. The [predeclared 10% test](protocol.md) failed. The eight-row worker passed the smaller improvement test against both the previous fused worker and stock Uzu.

[Kernel experiments](EXPERIMENTS.md) · [Reproduction](REPRODUCE.md) · [Stats](stats.json) · [Responses and hashes](chats.jsonl) · [Process log](sessions.jsonl) · [Model replay](parity.jsonl)

![Per-chat savings by response length](target.png)

## What to run

```bash
./qwen mirai --reuse "How do I get started with astrophotography?" 256
./qwen mirai --fused "How do I get started with astrophotography?" 256
```

I recommend `--reuse` for sustained generation on this Mac. The previous `--fused` control, existing defaults and GGUF server remain available. This experimental CLI handles the pinned Mirai Qwen3.5-4B-S conversion, greedy decoding, one sequence and up to 1,024 combined tokens. The CLI also pays startup. Timed requests used warm processes. The 24-token calibration was slower with reuse, so the advantage for very short replies remains uncertain.

## Matched human chat requests

The [manifest](sources.json) pins reviewed human questions from [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1). The previous validation pool had only 17 unused roots. We switched to the training split and excluded earlier trial IDs and text hashes. These are fresh single-turn prompts for our benchmarking. We cannot tell whether the model saw them in training. Inputs ranged from 24 to 136 tokens in six languages. All engines reached every cap, producing 8,960 tokens each. No reserve questions were needed.

The controls were the [previous fused worker](../uzu-ffn/README.md) and stock Uzu 0.7.5 on the same converted weights and 32 GiB M4. Across 36 launches every worker exited before the next started. Each engine order covered five prompts. Each launch had one eight-token warm-up. We measured 90 blocking loopback HTTP requests through receipt of the full body and 90 separate one-token probes. The [stock logs](server.log) show zero prefix hits in all 72 completions including warm-ups. Both lab builds used the same Node adapter. Stock used its own HTTP server.

| Output cap | Previous median | Eight-row median | Uzu median | Paired saving vs Uzu | Wins | ≥10% saved |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 8.66 s | 8.57 s | 8.71 s | 5.64% | 8/10 | 3/10 |
| 256 | 15.28 s | 14.52 s | 16.50 s | 11.04% | 10/10 | 7/10 |
| 512 | 30.59 s | 30.01 s | 32.41 s | 6.62% | 10/10 | 1/10 |

The ratios are computed per question before taking the median. Each cap used different prompts. That prevents a causal claim about the effect of reply length. One timed response per engine per question on one Mac limits what we can infer about other days and devices.

| Full request comparison | Wins | Median saved | 95% by question | 95% by launch block |
|---|---:|---:|---:|---:|
| Eight rows vs Uzu | 28/30 | 6.89% | 5.64 to 10.41% | 4.87 to 10.74% |
| Byte-identical replies vs Uzu | 24/26 | 6.89% | 5.10 to 10.95% | 3.95 to 11.55% |
| Approximate backend duration vs Uzu | 28/30 | 6.11% | 3.59 to 9.25% | 3.46 to 9.43% |
| Eight rows vs previous fused | 22/30 | 3.22% | 1.18 to 4.36% | 0.49 to 4.53% |
| Previous fused vs Uzu | 25/30 | 4.58% | 2.33 to 7.21% | 2.27 to 6.78% |

Intervals use 10,000 bootstrap draws. The two losses against stock were 128-token chats 339 and 1768. Dropping any one block left the median saving between 6.63% and 8.42%.

![Consistency across launches](stability.png)

## First token and sustained decode

The eight-row worker reached the first token sooner by backend clock on 13/30 prompts. Its median paired delay was 2.29% longer than Uzu's, with a wide interval crossing zero. Comparing the separate medians of 360 and 395 ms would reverse that conclusion. The separate [one-token HTTP probes](one.jsonl) favored our server on 29/30. Stock spent about 199 ms outside its logged first-token interval at the median, versus 2.5 ms for our adapter. Neither probe measures time until streamed text becomes visible.

Median estimated generation rates were 17.22 tok/s for eight rows, 16.52 for the previous worker and 15.81 for stock, counting tokens after the first through HTTP completion. The paired rate gain over stock was 10.43% (95% interval 6.99–12.76%). Using the worker's internal clock and stock's rounded logged rate reduces it to **8.70%** (6.30–10.50%). Throughput and whole-request time saved answer different questions.

![Latency and throughput with both controls](overview.png)

## What changed

One 16-value activation load now serves eight matrix rows. The FFN computes four gate/up pairs at once, while the vocabulary projection still scores every row. The [sweeps](EXPERIMENTS.md) tested different packed layouts, arithmetic, row counts and threadgroups. The selected kernels use the original QTIP Gaussian tape. Both workers allocated 1.40 GB on Metal. A larger 1.97 GB layout lost in calibration.

The separate profile measured 13.65 → 11.76 ms for gate/up, 6.99 → 6.75 ms for down and 5.81 → 5.21 ms for the vocabulary projection per decode step. Extra encoders and changing GPU clocks limit attribution. The isolated kernels and 10-token screen favored reuse. The 24-token confirmation lost 4.4% at the median and won 5/12. We kept the candidate fixed for the holdout and report both outcomes.

![Memory, launch cost and per-step GPU timing](cost.png)

## Correctness

- All 30 prompt ID sequences and generated token sequences matched between our two builds. All three engines agreed on the 30 one-token answer hashes. On eight other reference sequences every one of 744 snapshots matched instrumented Uzu, including FP32 recurrent and convolution state, BF16 logits and 736 consumed token decisions. The [reference digests](trace-hashes.json) matched the previous study. The [limits test](limits.json) accepted 1,022 + 2 tokens and rejected overflow.
- Stock text was byte-identical on 26 of 30 timed requests. Rows 379, 1341 and 1907 differed only in trailing whitespace. On 1185 the worker emitted one extra U+FFFD at the cap. An [untimed repeat](text-check.json) reproduced both original hashes and isolated the final character. The [output repair](utf8.patch) drops an incomplete UTF-8 suffix at the token cap. A [focused rerun](fixed.json) matched stock bytes and preserved all 256 token IDs.
- The [scored workers](binaries.sha256) and [installed CLI](installed.sha256) differ by this output repair. We kept the original timings and comparisons. The installed build passed [all 30 first-token checks](installed-one.json) and the [reuse](cli.txt), [fused](fused.txt) and [packed](packed.txt) smoke tests. We did not repeat the entire timed trial after the repair.

![Every chat with answer lengths and timing](pairs.png)

## What remains for 10%

The full set took 539.04 seconds versus 581.68 seconds for Uzu. That saves 7.33% in aggregate. Reaching 10% aggregate savings requires another 15.52 seconds, about 1.74 ms per decode step. The median paired gap is 1.92 ms per step. These budgets assume unchanged answer lengths. Closing either gap alone cannot establish a consistent 10% advantage.

The FFN still costs about 18.5 ms per profiled step. Next, test the long down projection separately from gate/up, and profile rotation plus quantization, which rose from 2.32 to 2.65 ms in this diagnostic. Reducing the time to first token alone has limited leverage on this mix. Only 2.67% of the eight-row worker's aggregate duration elapsed through the first token.

![Coverage by time saved and remaining gap](coverage.png)
