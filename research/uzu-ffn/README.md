# Does fused Mojo beat Uzu by 10% on the M4?

**No.** The fused worker finished faster on **23 of 30** new human questions. It saved **4.6%** on the median paired request, with a 95% interval of **1.45% to 7.41%**. Only **two** requests saved at least 10%. Both differed from the Uzu reply in trailing whitespace. On 27 byte-identical answers the median saving was 4.46%, with 21 wins and none at 10%.

[Protocol](protocol.md) · [Experiments and rejected variants](EXPERIMENTS.md) · [Reproduction](REPRODUCE.md) · [Statistics](stats.json) · [Raw requests](chats.jsonl) · [Process log](sessions.jsonl)

![Per-question savings and the 10 percent target](target.png)

## What changed

The [Mojo decode kernel](../../experiments/qtip.mojo) now combines up and gate projection with the SwiGLU activation. It removes 32 dispatches per generated token, bringing the count from 484 to 452. It preserves the original BF16 rounding with a small [Metal-generated table](../../experiments/trellis_rotate.h). The [prompt kernel](../../experiments/trellis_prefill.mojo) adds 24- and 48-token tiles to reduce wasted work. Compressed weights still serve both passes. Median worker footprint stayed at 1.58 GB, compared with 3.00 GB for stock. The lab process excludes the local HTTP adapter. Resident sizes were closer at 2.88 and 2.92 GB, respectively.

The new release path remains opt-in. Its median paired time saving against our previous packed worker was **1.00%** with a question-level 95% interval of **−0.11% to +3.37%**. That misses the published promotion threshold. No GGUF defaults or server paths were changed.

```bash
./qwen mirai --fused "Explain how maple syrup is made." 128
./qwen mirai --packed "Explain how maple syrup is made." 128
```

The one-shot CLI also pays startup. The scored workers stayed warm for their blocks. Experimental Mirai support remains greedy, single sequence and limited to 1,024 combined prompt and answer tokens.

![Prior and fused gains on the same holdout](impact.png)

The previous packed worker itself beat Uzu on 19 questions with a +2.02% median saving (−1.39% to +4.98%). Compare the workers directly to estimate the incremental gain. Subtracting two separately computed medians can give the wrong answer.

Only 12 of 30 prompts reached a changed tile. The eight that used the 24-token tile saved a median 10.1% on backend first-token latency versus the prior worker. Four that used the 48-token tile saved 23.2%. The other 18 lost 1.3%. These small subgroups are exploratory. The isolated [boundary experiment](tiles.jsonl) on fixed lengths had 20/20 first-token wins and 19/20 full-request wins at a two-token output limit.

## Full responses

Each comparison pairs the same question. Positive means less time. Intervals are percentile bootstraps over 10,000 draws. The block check resamples whole launches grouped by the questions shared across all three processes.

| Comparison | Wins | Median saved | 95% by question | 95% by block |
|---|---:|---:|---:|---:|
| Fused vs Uzu, all questions | 23/30 | 4.60% | 1.45 to 7.41% | 1.11 to 6.92% |
| Same reported output count | 19/25 | 6.26% | 1.28 to 7.66% | 1.28 to 7.54% |
| Byte-identical replies | 21/27 | 4.46% | 1.28 to 7.28% | 1.28 to 6.26% |
| At least 128 tokens, with reserves | 23/30 | 4.68% | 1.45 to 7.41% | 1.28 to 7.28% |
| Approximate backend-to-backend comparison | 20/30 | 3.27% | 0.09 to 6.15% | 0.09 to 5.79% |
| Fused vs previous packed | 20/30 | 1.00% | −0.11 to 3.37% | 0.28 to 3.81% |

| Output cap | Median prior | Median fused | Median Uzu | Paired saving vs Uzu | Wins | Saved ≥10% |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 8.89 s | 8.42 s | 8.94 s | 3.05% | 5/10 | 1/10 |
| 256 | 15.72 s | 15.79 s | 16.74 s | 7.10% | 9/10 | 1/10 |
| 512 | 30.59 s | 30.42 s | 32.23 s | 3.21% | 9/10 | 0/10 |

The fused worker won 11 of 12 launch blocks against Uzu by block median. Leaving any one block out gave median savings of 4.31–5.44%. We collected one full request per question and engine. There is still uncertainty about repeatability across days and devices.

![Performance across three workers](overview.png)

## First token and sustained generation

Uzu reached the first token sooner on 20/30 questions by the backend clocks. Median times were 235 ms for stock, 333 ms for fused and 356 ms for prior. The fused worker took 21.6% longer than stock on the median paired start. Separate [one-token HTTP probes](one.jsonl) favored the lab adapter on 28/30. Uzu spent a median 206 ms outside its logged first-token interval versus 2.6 ms for fused on the same probes. The [clock definitions](../uzu-packed/README.md#two-clocks-explain-the-first-token-puzzle) differ, and neither is streamed time to first visible text.

Using HTTP time after the backend first token, median decode was 16.44 tok/s for fused, 16.13 for prior and 15.77 for Uzu. One lab answer contained a single token, so 29 pairs have a decode rate. Stock's own logged first-to-last rate was 15.95 tok/s at the median. Using that rate and the worker's internal timer reduces the paired throughput advantage from 5.05% to 3.33%. The internal comparison reconstructs stock durations from rounded logs. Both lab builds used the same Node adapter. Stock used its built-in HTTP server.

## Correctness and isolation

The [input manifest](sources.json) pins reviewed OpenAssistant validation roots across six languages, screened against earlier IDs and text hashes. Prompt lengths were 15–189 tokens. Fresh refers to our trials. We do not know what the model saw during training. All engines ran on the same 32 GiB Apple M4 using the same [converted Mirai Qwen3.5-4B-S weights](../uzu/weights.sha256), greedy decoding and thinking disabled.

- We waited for each process to exit before loading the next. The [42 process lifetimes](sessions.jsonl) cover 36 primary launches plus six for two reserve prompts. Each of the six engine orders covered five primary questions. The [stock log](server.log) has 78 completions and zero prefix cache hits.
- All 30 fused token sequences matched our previous worker, as did every one-token response hash across all engines. The stock text differences on rows 1565, 350 and 1918 disappeared on trimming trailing whitespace. Stock reported one more token on each of five early stops. Totals were 7,986 for each lab build and 7,991 for stock. The primary score includes the one-token reply. The secondary 128-token minimum replaces rows 627 and 688 with reserves 265 and 615.
- On separate known prompts, [forced replay](parity.jsonl) matched every one of 744 snapshots from the instrumented Uzu source, including 736 consumed token decisions, FP32 recurrent and convolution state and BF16 logits. The [tensor hashes](trace-hashes.json) match the preceding study. Only stock 0.7.5 served timed requests. Numeric replay and text equality establish implementation agreement on these inputs. They do not assess answer quality.

The [installed build](installed.sha256) passed the [fused](cli.txt), [packed](prior.txt) and [original](default.txt) CLI smoke tests. It reproduced the 744 replay records and matched [prompt IDs and first tokens](installed-one.json) from all 30 timed fused runs. The [boundary checks](../../experiments/trellis_limits.mjs) covered prompt sizes 1, 16, 17, 24, 25, 32, 33, 48, 49, 63, 64 and 65. The [limit test](installed-limits.json) accepted 1,022 + 2 tokens and rejected 1,023 + 2. Timings belong to the [frozen workers](binaries.sha256). Rebuilding changed the hashes of 16 shared GPU libraries, so these checks establish correctness on the tested cases only.

![Every human question, including early stops](pairs.png)

## Next experiment

The 30 complete requests took 500.98 seconds fused versus 523.28 seconds stock. Only 14.16 seconds of fused time elapsed through the first token. Saving 10% of **aggregate** stock time would require another 30.03 seconds, about 3.8 ms per subsequent token on this mix. The median paired target is separate. Even eliminating the entire first-token wait would miss this aggregate target.

Focus the next test on arithmetic in the compressed decode loop, especially the two-wide tape and the output vocabulary projection. Profile those formats separately before another fusion pass. The [calibration results](EXPERIMENTS.md) show why dispatch count alone makes a poor selection criterion.
