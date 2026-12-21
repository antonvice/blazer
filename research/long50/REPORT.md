# Qwen3.5-4B on Apple M4 · 50 longer replies

**Keep ordinary Q4 decoding as the default.** Moving the three timing samples later in generation won 25 of 50 requests against plain llama.cpp. It saved 0.26% at the median and delivered first text 4.55% later. The [earlier 12-prompt result](../polyglot/REPORT.md#second-shutdown-test) of 9.6% less total time on the median pair did not reproduce here. The installed `--mtp-smart` policy remains unchanged.

![First text, decode and total elapsed time by response budget](long50.png)

## What we measured

All 150 Q4 requests reached their caps and the three paths returned **byte-identical text on all 50 prompts**. The test generated 33,024 tokens. Plain means the unmodified [Unsloth llama.cpp fork](../../engine/models.json) at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. Our engine uses its runtime and Metal target kernels. Every Q4 arm used the same Q4_K_M file. Both MTP arms used the same Q4_K_M sidecar, 65,536-row adaptive shortlist, Mojo draft cache updates, three guesses per full pass and early streaming.

**Upfront** is the installed policy. It measures three ordinary target steps immediately after the prompt. **Interleaved** measures an ordinary step after verification passes 2, 4 and 6. Both [policies](../../experiments/smart_mtp.inc) stop proposing tokens when [Mojo](../../experiments/smart_mtp.mojo) finds that total time per committed token over eight full verification passes exceeds 108% of that request's reference median. First text arrives before either schedule samples the target. The timing of those samples cannot explain a first-text difference.

| Q4 path | Median first text | Pooled decode | Sum of all 50 requests | Paired median time saved vs plain | Faster replies |
|---|---:|---:|---:|---:|---:|
| Plain llama.cpp | 702 ms | 11.08 tok/s | 1,025.06 s | — | — |
| Upfront | 728 ms | 11.26 tok/s | 1,010.51 s | 0.47% | 26/50 |
| Interleaved | 729 ms | 11.29 tok/s | 1,010.46 s | 0.26% | 25/50 |

Interleaving saved **14.60 s in total** against plain, including 7.60 s on a single Hindi plan. Its largest loss was 5.96 s on an Arabic story. Compared with the installed policy the difference was only **56 ms across the whole set**. Neither schedule won consistently. The revised path beat plain on both first text and decode for 11/50.

When we resampled the ten languages, the middle 95% of median time savings against plain ranged from −2.45% to +3.09% for interleaved and from −1.58% to +2.00% for upfront. Against upfront the interleaved range was −1.67% to +1.11%. The interleaved first-text penalty vs plain ranged from 1.63% to 7.45%. These ranges measure sensitivity to language mix. Each prompt ran once per arm, so they omit run-to-run variability.

## Conversation and length

![Time saved on each of the 50 prompts](prompts.png)

On the ten everyday advice prompts, the interleaved path beat plain just **3/10** times. It took 2.8% longer overall on the median pair, with 10.1% later first text. Upfront won 5/10 and saved 0.3% at the median. Planning prompts looked more promising. The 256-token block won 9/12, while the 512-token stories won 3/8. Task and budget vary together.

## Where the extra time went

| Measured Q4 work | Upfront | Interleaved |
|---|---:|---:|
| Median ordinary reference | 68.2 ms | 81.7 ms |
| Requests shutting down | 47 | 46 |
| Median token at shutdown, among stops | 21 | 36.5 |
| Tokens generated after shutdown | 8,554 | 8,149 |
| Full-head fallbacks | 8 | 13 |
| Guesses accepted / proposed | 1,147 / 3,313 | 1,394 / 3,780 |
| Target decode passes | 9,811 | 9,564 |
| Time in target decode | 935.35 s | 926.87 s |
| Time drafting | 35.88 s | 42.31 s |

The revised schedule bought 247 extra accepted tokens and removed 247 target passes. It saved 8.48 s inside target decode, spent 6.43 s more drafting and lost nearly all the balance to other request work. On the eight stories it stopped drafting every time. **3,736 of 4,096** story tokens came after shutdown. Changes to four-position verification can affect only a small part of those runs.

## First text and verification memory traffic

We made two isolated changes to the target graph. Neither is in the main 50-prompt numbers or the public CLI.

1. **Write hidden states directly.** The pinned build already keeps the target activations on the GPU. After normalization, it copies the results to the draft input buffer by row index. The [Mojo function](../../experiments/handoff.mojo) checks for ordered contiguous rows and returns a byte offset. A [graph input](../../experiments/handoff.inc) rechecks the offset on reuse so later microbatches write to the correct region. The [experimental build](../../experiments/build_handoff.mjs) makes the final scale operation write directly into that Metal buffer. Other layouts keep the original scatter.
2. **Skip unused rollback writes.** In this backend, the recurrent cache carries pending K, V, gate and beta inputs only when the current batch can still be rolled back. The experiment skips four writes per recurrent layer when the pending count for the next step is zero. It still consumes pending inputs from the preceding step and preserves all writes on verification batches that can be rolled back.

The scale of the transfer is small. Each hidden row contains 2,560 floats. A direct write removes a 40,960-byte copy on a four-position pass. A 616-token prompt avoids a 6,307,840-byte copy. These are logical payload sizes. We did not measure DRAM traffic with hardware counters.

**Correctness.** The [unit checks](../../experiments/handoff_test.cpp) include negative, duplicate, reordered, noncontiguous and out-of-range rows. On a [separate 96-token run](handoff-parity.json), 37 full verification passes used the same guesses. All 48 prompt activation rows, 39 draft cache dumps, 16 target logit rows and four saved recurrent states matched byte for byte. We took a snapshot after each possible number of accepted guesses from zero through three. This checks live rollback state. Unused scratch rows when the pending count is zero need not match.

In the [first split-prompt check](split-live.json), the first eight passes had identical acceptance patterns. One timing measurement triggered shutdown and the other continued, so the test failed its equal-draft-count check despite matching output text. We repeated the [616-token test](split.json) with a fixed draft schedule solely for correctness. The five microbatches wrote at the expected offsets. Both proposed 36 tokens, accepted 11 and generated identical 24-token replies.

**Latency screen.** Six older prompts, five conversations and a report, ran twice at six tokens with one warm server resident. The second block reversed both launch order and prompt order. Each variant used the same interleaved server and experimental library. Both changes were disabled in the control. All 48 [outputs](handoff.json) agreed within prompt. Values are median paired percentages of time saved.

| Change | First text | Earlier replies | First block | Reversed block | Whole request |
|---|---:|---:|---:|---:|---:|
| Direct write | −1.83% | 5/12 | −47.88% | +3.81% | −3.10% |
| Skip unused writes | +3.65% | 8/12 | −13.74% | +6.36% | +3.93% |
| Both | +3.47% | 8/12 | +3.47% | +2.80% | +1.16% |

**Confirmation.** Only the combined version improved median first-text time in both orders. We tested it on [12 other prompts](../polyglot/followup-prompts.json), each twice at 24 output tokens. Two resident servers received one request at a time. Each prompt ran once in each order. All [24 pairs](confirmation.json) produced identical text. The combined version saved 0.74% on first text (13/24 wins) and 1.46% on whole time (14/24). First text took 1.26% longer when the test ran first and 4.29% less when it ran second. This is too sensitive to order to enable by default.

**Next experiment.** Run identical, recorded 512-token continuations through the ordinary target and the target after MTP shuts down. Measure Q4_K feed-forward time, vocabulary projection, recurrent replay and remaining draft bookkeeping separately. This can identify what still costs time on the 91% of story tokens generated after shutdown.

## Modular MAX on the same conversations

![First text and generation compared with MAX](max.png)

The [BF16 run](bf16.json) covers all ten everyday advice prompts at 128 output tokens. We used one warm server at a time. MAX ran first on five prompts and second on the other five. The local MAX installation [rejected Q4_K](../4b-conversation/max.txt), so these are separate BF16 target measurements. Our path used a BF16 GGUF target, the Q4_K_M sidecar and the interleaved policy. MAX 26.7.0 used the original BF16 safetensors with overlap scheduling, prefix caching disabled and no MTP. All ten MAX requests echoed the exact same prompt IDs that we supplied to the other engines.

The interleaved path finished sooner in 10/10 pairs. It saved 32.4% at the median and 89.27 seconds across all ten. Its median first text arrived in 729 ms vs 1,205 ms for MAX. Pooled decode was 6.34 vs 4.47 tokens/s. The median of the paired decode gains was 48.0%. Only the Spanish reply matched exactly. Its time saving was 32.7%. The remaining replies differed, which can change prediction difficulty. The comparison measures the two complete configurations at a fixed budget.

**Quality caveat.** The Japanese café prompt explicitly requested a Japanese letter. All three Q4 paths began in Chinese and later switched to Japanese. Both BF16 configurations also began in Chinese. We kept this prompt in the results. Timing and exact text parity do not measure instruction following. We did not grade the answers.

## Protocol and data

- We [froze](frozen.sha256) 50 [synthetic prompts](../../experiments/long50.txt) before timing. Each language has five tasks. None of the 50 messages duplicates a full message in the earlier archived prompt sets we checked. No main prompt was used to tune these two schedules. The memory changes used older prompts in a separate experiment.
- All engines received the same [rendered IDs](inputs.json), 61–131 input tokens per prompt. Tests ran locally on a 32 GiB M4 MacBook Air with greedy decoding, thinking off, one active request, 4,096 context, no prompt caching and an unrelated warmup. Measurements exclude loading, compilation, template rendering and tokenization. The two MTP paths use a 1,024-token microbatch and stock uses 512. All main prompts fit in either.
- In each of four Q4 blocks, three resident engines rotated through all six permutations. Interleaved ran before plain in 24 pairs and after it in 26. Their respective median savings were +0.80% and −1.10%. System swap usage was 10,690 MiB at the start and 10,610 MiB at the end. Thermals and background activity were uncontrolled. The two experimental engines had diagnostic markers enabled.
- Time to first text ends at the first nonempty streamed text, which can lag the first token. Whole time runs from submission to stream completion on loopback. Decode rate divides tokens after the first by the remaining time. Pooled rates divide summed counts by summed times. Each paired percentage uses the control for that prompt as its denominator. Our [analysis](../../experiments/long50_stats.mjs) resamples entire languages 10,000 times with replacement, keeping all five prompts together.

[Reproduce](REPRODUCE.md) · [Q4 requests](requests.jsonl) · [Pair statistics](summary.json) · [Per-step measurements](stages.json) · [BF16 requests](bf16.json) · [Model hashes](../q6/models.txt) · [Run environment](environment.txt) · [Checksums](sha256.txt)
