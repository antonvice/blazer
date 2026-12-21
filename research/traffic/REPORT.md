# Qwen3.5-4B on M4 · Faster drafting, slower first text

**Compact MTP cut full request time by 8.2% and won 24 of 32 paired requests against tuned stock llama.cpp.** Decode throughput improved 13.1%. The first visible text arrived 7.5% later. These are median paired changes across eight short conversations, four orders each. For independent generation try `./qwen run --fresh --mtp-compact --tokens 64 "Why do clouds float?"`. For ongoing chat preserve prompt reuse. Ordinary decoding remains the default.

| Fresh requests | Tuned stock tok/s | Compact tok/s | First text vs stock | Full time vs stock | Faster |
|---|---:|---:|---:|---:|---:|
| Original chats, 24 tokens | 11.62 | 13.02 | +8.44% | −7.46% | 12/16 |
| Second set, 32 tokens | 10.78 | 12.47 | +6.24% | −11.92% | 12/16 |
| Separate public CLI test, 64 tokens | 10.64 | 11.49 | +14.04% | −7.38% | 6/8 |

The rates shown are medians within each arm. Percentages compare each request to its own control before taking the median. The eight prompt medians ranged from 20.8% less time for the train itinerary to 4.3% more time for growing herbs. Seven improved. [Omitting any single prompt](sensitivity.json) left a 7.7–9.3% median saving. This is a sensitivity check on these eight prompts. A general speedup needs broader evidence. Neither block met the previous 10 in 12 promotion standard, equivalent to at least 14 in 16 with every prompt median faster.

![Paired time to first text, full responses and isolated cache comparisons](requests.png)

### Public CLI check on four additional prompts

Two servers, two orders, no stage timer. The public command `./qwen serve --fresh --mtp-compact` beat stock in six of eight pairs. All 16 outputs matched within their pairs through 64 tokens. This separate test is excluded from the main 32-pair estimate.

| Prompt | Median paired total time change | What the draft head did |
|---|---:|---|
| Apartment move | −3.35% | Kept the shortlist |
| Piano practice | −14.17% | Kept the shortlist |
| Airport story | −10.15% | Reverted to full after 2 of 16 generated tokens fell outside the shortlist |
| Tree colors in Chinese | +16.67% | Started full because 29 of 43 prompt tokens were outside the shortlist |

Only one Chinese prompt was timed. This is a reason to test routing by vocabulary coverage, with separate prompts for validation. It doesn't support a general conclusion about Chinese or other languages.

## What changed

1. **Prompt processing.** With prompt reuse already off, the [pinned server](https://github.com/unslothai/llama.cpp/blob/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a/tools/server/server-context.cpp#L4813-L4900) still splits off four tokens to support resuming from a checkpoint. `--fresh` selects the existing zero-checkpoint setting. The 48-token request went from batches of 44 and 4 to one batch of 48. Both MTP and stock can do this. We gave the stock control the same setting in the main comparison.
2. **Draft bandwidth.** The pinned backend already supports a [restricted vocabulary](https://github.com/unslothai/llama.cpp/blob/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a/src/llama-model.cpp#L2350-L2545) on several devices. The [library overlay](../../experiments/build_shortlist.mjs) enables it on this model’s plain shared or mapped Q6_K Metal storage. The existing BPE ranking and special-token rules select 65,536 rows without looking at test outputs. Scoring them visits 137.6 MB of weights instead of 521.5 MB. This costs an additional resident copy of about 138 MB including the row mapping. The full head stays available for fallback. Every target verification retains all 248,320 logits.
3. **Mojo cache graph.** After the prompt and after each verification the single-block drafter has to catch up with the verified tokens. For masked batches requesting zero outputs, the [Mojo graph](../../experiments/mtp_catchup.mojo) makes the two cache writes the only graph roots. Key normalization and rotary positions are preserved. Query projection, attention, output projection and the FFN have no consumers. The [binding](../../experiments/mtp_catchup.inc) delegates cache writes to the existing backend. Scoring batches, training, unmasked hidden outputs and special cache scaling or rotation keep the original path. The prior inline FFN experiment was off.

## Separating prompt work from decode

| Change | First text | Total time | Total wins |
|---|---:|---:|---:|
| Skip checkpoints on plain stock, original chats | −5.43% | −3.94% | 10/16 |
| Skip checkpoints on full MTP, original chats | −14.49% | −4.51% | 12/16 |
| Skip checkpoints on full MTP, second set | −23.29% | −2.01% | 9/16 |
| Add compact head and Mojo cache graph to fresh MTP, original chats | +0.39% | −7.47% | 10/16 |
| Add compact head and Mojo cache graph to fresh MTP, second set | −3.91% | −9.70% | 14/16 |

The two checkpoint tests used a 24-token cap. Measured prompt stages fell 15.0% and 23.6%. The last two rows use 24 and 32 tokens respectively. All comparisons use the same prompt within a pair. Different request caps and different prompt sets prevent attributing the change between blocks to output length alone.

Adding only the Mojo cache graph to the same shortlist reduced median paired request time by 3.8%, winning 21/32. The shortlist alone made drafting faster in every main pair but produced mixed full times, +5.3% on the first set and −9.9% on the second. The full head accepted 344/500 proposals, the shortlist 336/504. Dinner and story each lost one acceptance per repetition. The two shortlist variants had identical acceptance patterns on all 32 requests. The combined draft step fell 53.6% and 56.1% relative to full MTP. The timer includes pending GPU work that the host has to wait for.

![Isolated prompt and generation stages](stages.png)

## How much bandwidth did we save?

The [Metal graph trace](../../experiments/traffic_graph.inc) counts active nonempty quantized matrix operands once per use. A one-token proposal, two-token verification and cache update went from 3.397 GB to 2.949 GB, down 13.2%. The verifier accounts for 92.4% of the remaining weight footprint. A separate 48-token prompt with 12 generated tokens and seven identical proposals went from 28.86 GB to 23.38 GB including prompt processing, down 19.0%. These counts exclude token lookups, cache I/O and activations. Physical traffic depends on hardware caching and internal rereads.

![Quantized matrix footprint by phase](weights.png)

The [standalone Mojo GPU test](../../experiments/traffic_read.mojo) reads head-sized buffers and checks one sum per 512 bytes. Across two processes and 48 timed observations per cell, one read per wait took 12.39 ms for 521.5 MB and 3.30 ms for 137.6 MB. Effective input throughput was 42.1 and 41.7 GB/s respectively. With four reads per wait the medians were 48.2 and 42.7 GB/s. The [raw trials](bandwidth.json) varied from 7 to 98 GB/s. Apple lists [120 GB/s for this M4](https://support.apple.com/en-us/122210). This checksum workload includes dispatch and synchronization. It cannot establish DRAM utilization during inference.

## Correctness and limits

All 256 timed replies across the four main blocks matched the text of the corresponding control within each block. At the same prompt shape, [full MTP](fresh.json), [shortlist](short.json) and [Mojo cache updates](kv.json) produced identical bytes for the diagnostic's prompt hidden rows, all eight draft-cache snapshots, four target logit rows and both retained recurrent states. The comparison includes one accepted proposal and one rejected proposal after rollback. All seven proposed tokens matched in this 12-token diagnostic.

The prompt shape change itself introduced rounding differences. Relative L2 errors were 0.0335% for all 48 × 2,560 prompt values, at most 0.0166% for the four logit rows, and 0.0367% and 0.0213% for recurrent states after acceptance and rejection. All four greedy choices agreed. This covers greedy text generation on the pinned pair of files. Sampled generation, other quants and long-context numerical parity remain open.

The [public CLI checks](cli.json) include a 617-token input split into 512 and 105 rows. The Chinese request switched back to the full draft head because 25/39 input tokens were outside the subset. With reuse enabled the repeated prompt reused 93/97 tokens and matched the uncached answer. These checks compare output prefixes, without grading answer quality.

## Method

Apple M4, Mac16,13, 32 GiB, macOS 26.6.2. Same Qwen3.5-4B Q4_K_M target, Metal, flash attention on, context 4,096, one slot, four CPU threads and greedy decoding. Stock is the unmodified [pinned Unsloth llama.cpp fork](https://github.com/unslothai/llama.cpp/tree/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a). MTP uses the native Mojo graph with the separate Q4_K_M sidecar. No MAX or cross-machine comparison was made here.

Four resident servers per main block, one active request at a time, eight warm-up tokens per server, rotating positions per prompt. Times are measured from the streaming client through first visible text and through stream completion. Decode rate uses the remaining tokens after first text. The main MTP arms carry the same stage timer. Disk snapshots and graph tracing ran separately. Timed prompts had 43–112 tokens. The Mac had roughly 8.4 GiB of existing swap in use. Background activity included local compilation during part of the early screening. Treat the paired measurements as local evidence. Loading and first-time head allocation are outside these timings.

[Reproduce the experiments](REPRODUCE.md) · [Inputs](inputs.json) · [Requests](requests.jsonl) · [Stage timings](stages.json) · [Paired results](summary.json) · [Checksums](sha256.txt)
