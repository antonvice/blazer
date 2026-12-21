# Qwen3.5-4B on Apple M4 · Two-token verification and first text

**Keep compact MTP available for fresh requests. Leave the new Q6_K kernel in the lab.** On eight chats, compact MTP with the Mojo projection finished 8.4% sooner than tuned stock llama.cpp in the median pair. It won 22/32 requests. Existing compact MTP already saved 7.0% and won 21/32. The direct comparison between them was much closer and changed direction between prompt sets.

[Reproduce or run the experimental server](REPRODUCE.md) · [All warm Q4 requests](requests.jsonl) · [BF16 requests](bf16.json) · [Paired results](combined.json)

## What does the user see?

| Paired change on 32 requests | First visible text | Decode rate | Full time | Faster full replies |
|---|---:|---:|---:|---:|
| Compact MTP vs tuned stock | +6.06% | +12.36% | −7.00% | 21/32 |
| Compact MTP with Mojo Q6 vs tuned stock | +1.17% | +11.27% | −8.41% | 22/32 |
| Change only the projection in compact MTP | −0.61% | −0.42% | −1.04% | 18/32 |
| Publish first text before draft setup vs normal Mojo Q6 | +3.46% | +1.27% | +1.74% | 15/32 |

The comparisons are paired within prompt and round. Each percentage is a median of individual ratios. Subtracting two rows or dividing two arm medians gives a different statistic. Timings cover fixed-length answer prefixes, including loopback streaming. The percentage for the decode rate improves as it goes up. Lower times are better.

On the first four chats, changing the projection alone **added 2.90%** to elapsed time. On the other four it **saved 2.24%**. Omitting one prompt at a time moved the combined estimate from 1.41% faster to 0.41% slower. Against stock, the same omission check still favored the whole MTP setup by 6.36–11.63%. The dinner and follow-up prompts were slower than stock, while the train itinerary sped up most at 21.38%. All eight prompts had four repetitions, so the 32 pairs do not represent 32 independent tasks.

![Paired changes in verification, total time and first text](requests.png)

## What the Mojo GPU kernel does

The target is a Q4_K_M file with a tied **Q6_K** vocabulary matrix. The [Mojo kernel](../../experiments/q6_air.mojo) unpacks six-bit weights with signed sub-block scales and a half-precision block multiplier. One SIMD group scores up to four vocabulary rows, reusing each unpacked weight for both positions with FP32 accumulation. It produces all 248,320 logits per position and uses the same buffers as the native graph. The [dispatch guard](../../experiments/q6_dispatch.inc) checks shapes, types, strides, alignment, scale and precision. Only the matching pair enters this path in the request tests. The stock kernel handles other operations and all one-position requests.

A key correction to the proposed optimization is that the [pinned llama.cpp Metal implementation](https://github.com/unslothai/llama.cpp/blob/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a/ggml/src/ggml-metal/kernels/mul_mv_mma.metal#L652-L735) already shares dequantized weights across positions. The captured pair used `kernel_mul_mv_mma_q6_K_f32_nt4_rt1`. Both paths have a 521,472,000-byte logical weight input (248,320 rows × 10 blocks × 210 bytes). There is no 2× reduction in weight bytes available from pairing. These are input sizes. Hardware memory traffic was not measured.

* **[Initial screen](kernel.json)** · Six two-position and two one-position Mojo variants with matching stock controls. Four launches, 30 rotated sets per launch, 1,200 synchronized graph timings on the explanation capture. The four-row, four-wide pair measured 14.84 ms vs 15.28 ms. The median paired reduction was 3.89% and all four launches favored it. The single-position candidates took 8.00% and 18.72% longer than stock.
* **[Independent check](confirm.json)** · Only the selected pair vs stock. Editing, extraction and YAML captures in forward and reverse order, with 40 alternating pairs per launch. Stock measured 19.65 ms and Mojo 20.37 ms. Across 240 pairs Mojo won 109. Each of the six launch medians favored stock, with a median paired increase of 1.80%. The confirmation ran later and used a different mix of kernels. The test cannot isolate the cause of the reversal.
* **In the server** · The whole target verification step shifted by −0.66% across 32 pairs, with 18 wins. Existing compact MTP took roughly 116–118 ms per verification. Even reproducing the initial 0.44 ms difference in every verification would save only about 0.4% of that stage. This is an estimate from isolated times, separate from the measured change.

![Initial kernel screen and independent confirmation](kernel.png)

## First visible text

The two-position kernel first executes **after** the first token. I tried [publishing that token before scheduling draft cache work](../../experiments/q6_first.mjs) for an uncached, streaming, single-slot greedy request. Submission normally took 0.78 ms on the original chats and 0.66 ms on the second set. These are host timings for an asynchronous call. Target prompt processing took 551 and 502 ms respectively. Subtracting the synchronized target time from each client's first-text time left a median paired saving of 0.67 and 1.48 ms in the remainder. The actual client median was 3.46% later, winning just 11/32. The probe stays off.

A separate four-token screen tested individual changes to existing compact MTP. All prompts fit within 128 tokens, so the smaller setting still submitted each as one batch. All 96 candidate replies matched their respective controls. Each test used four resident servers and one active request.

| First text vs compact MTP | Original chats | Second set | Combined | Wins |
|---|---:|---:|---:|---:|
| Limit batch and microbatch to 128 | −7.69% | −11.24% | −8.14% | 23/32 |
| Request eight SIMD groups for Gated DeltaNet prefill | +2.39% | −5.10% | −1.63% | 19/32 |
| Disable flash attention | −2.62% | −7.61% | −6.90% | 20/32 |

**The smaller batch limit did not reproduce the startup gain.** A [separate two-server test](summary.json) used 32-token replies on four other prompts about moving, piano practice, travel fiction and tree colors in Chinese. First text took **4.25% longer** and improved in just 6/16 pairs. Target prompt time rose 4.77%. Complete replies still finished 4.76% sooner, with 13/16 wins. All 16 pairs agreed on text and draft decisions, including the fallback to the full head during the story and from the start of the Chinese prompt. This changed server count, prompts and reply budget together. The result leaves the source of the difference open. Keep the current batch settings.

![Paired first-text tests including the two-server confirmation](first.png)

## Modular MAX and llama.cpp

For the three-way comparison I used the original Qwen3.5-4B BF16 checkpoint. The local MAX 26.7.0 build [rejected Q4_K in the earlier compatibility test](../4b-conversation/max.txt). MAX used its two original safetensors, GPU 0, overlap scheduling and prefix caching off. Both llama.cpp-based engines used the corresponding BF16 GGUF conversion, which retains some tensors as F32. All three used ordinary decoding. The new Q6_K kernel does no work in this comparison.

| BF16 on the original chats · 24 tokens | First text | Decode | Complete | Text matches vs stock |
|---|---:|---:|---:|---:|
| Stock llama.cpp | 713 ms | 4.42 tok/s | 5.88 s | 16/16 |
| Native Mojo graph | 690 ms | 4.34 tok/s | 6.03 s | 16/16 |
| Modular MAX | 1,201 ms | 4.40 tok/s | 6.29 s | 12/16 |

The native graph streamed first text sooner than MAX in **16/16** comparisons, with a 36.1% paired median reduction. It finished sooner in 12/16, saving 8.0% in the median pair. MAX generated slightly faster after first text. MAX's prompt IDs matched in all 16 trials. The four story continuations diverged, so equal token budgets still leave different work. For stock and native, the client verified prompt lengths and all answer text matched.

There were two rounds per order. The first ran stock → MAX → native. The second ran native → MAX → stock. A server completed its whole block before the next one started. MAX was in the middle both times. Median stock completion time shifted from 5.78 to 6.36 seconds across the runs. Some local build work overlapped the initial block. These are warm, sequential measurements on a shared computer, with four distinct prompts. They do not establish a durable engine ranking. The table reports arm medians, so their ordering may differ from the median of paired ratios.

![First visible text, completion and generation rates by precision](engines.png)

## Correctness and limits

The [state check](parity.json) compares existing compact MTP to the four-row Mojo projection on the same 48-token prompt and 12-token prefix. The two 248,320-logit rows for the first acceptance and the two for the first rejection had a maximum absolute difference of 0.00000668. All four greedy choices matched. The prompt's 48 × 2,560 hidden values, all seven draft proposals, eight draft-cache snapshots and the two retained recurrent states after acceptance and rollback matched exactly. The three additional projection captures had a worst difference of 0.0000101 or less. The shared AIR binding also passed the previous two-position feed-forward dispatch test and both fallback cases.

All 96 MTP replies in the main Q4 blocks matched their stock text and finish reason. Each MTP variant accepted 336 of 504 proposals with identical sequences of acceptance and rejection. For each Q6 variant the dispatch count matched the number of two-position verifications including warm-ups. The early-streaming variant was checked for text and acceptance decisions. Its internal caches were not dumped. A separate 64-token [streaming server check](REPRODUCE.md#try-the-selected-kernel-locally) dispatched the four-row kernel 35 times and accepted 27 drafts. No sampled decoding, long-context or other-device claim follows from these tests.

## Measurement notes

* M4, 32 GiB unified memory, macOS 26.6.2, native Metal. The unmodified control is the [pinned Unsloth llama.cpp fork](https://github.com/unslothai/llama.cpp/tree/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a). Our native build uses a Mojo decoder graph with llama.cpp storage, tokenizer, Metal backend and HTTP server. The GPU variants were compiled from Mojo 1.2.0 to AIR and linked into separate Metal libraries. The CLI and default runtime were left unchanged.
* One active streaming request, context 4,096, one slot, four CPU threads on llama.cpp, temperature zero, thinking off. Flash attention enabled on llama.cpp except for the explicit ablation. No prompt reuse, zero context checkpoints, one eight-token warm-up per server excluded. The clock runs from the loopback request to the first nonempty text chunk and to stream completion. The decode rate divides the remaining token count by the time from that chunk to completion. A chunk can contain multiple tokens.
* The main Q4 blocks rotate four resident servers through all positions per task. Compact MTP uses a separate Q4_K_M head, the existing 65,536-row shortlist with fallback, the Mojo draft cache graph and one proposal at a time. Only the MTP servers have stage timers. The experimental projection also emits a dispatch marker. Full-request timings include this instrumentation. The stock server has neither. Machine load varied, and system swap in use was about 8.7 GB during the main comparisons. These are local observations on a shared Mac.
* The previous promotion rule required at least 14 wins per 16 pairs, matching outputs and lower median time on every prompt in both sets. No new Q6 configuration qualified. Repeated timings of the same prompts measure variability. They do not establish a population speedup.

[Prompt strings and IDs](inputs.json) · [Per-block comparisons](summary.json) · [Stage timings in microseconds](stages.json) · [Run commands](REPRODUCE.md) · [Model fingerprints](models.txt) · [Checksums](sha256.txt)
