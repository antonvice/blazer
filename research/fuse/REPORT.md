# Qwen3.5-4B on Apple M4 · Fused recurrent output and FFN

**The new kernels missed the 10% target.** The [selected build](choice.json) saved 1.66% in median paired time against stock and 1.35% against our previous Q5_K option. Only one of twelve conversations averaged at least 10% savings against stock. None did so in both orders. The repeat against Q5_K alone found no clear benefit from adding both fusions. Keep the existing CLI defaults. The new build remains a lab experiment.

This [autoresearch run](program.md) changes the kernel and holds the evaluator fixed. All measurements are from a 32 GiB M4 MacBook Air. The control is the [unmodified Unsloth llama.cpp distribution](../../engine/models.json) at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. Native uses our Mojo graph builder on that backend. The [previous option](../step/REPORT.md) adds a two-row Q5_K input kernel. The candidate keeps that kernel, fuses recurrent normalization and gating, and finishes the output projection and residual addition together. All four use the same Q4_K_M GGUF. Both recurrent projections are stored as Q5_K.

[Trial ledger](results.tsv) · [Reproduce](REPRODUCE.md) · [Modular code and compiler notes](NOTES.md) · [Environment](environment.txt) · [Checksums](sha256.txt)

## Twelve unseen conversations

![Two orders of Q4_K_M chat requests](q4-chats.png)

| Q4_K_M engine | Median first text | Pooled decode | Median request | Total for 24 |
|---|---:|---:|---:|---:|
| Stock llama.cpp | 1,027 ms | 9.14 tok/s | 8.29 s | 206.24 s |
| Native | 1,123 ms | 8.84 tok/s | 8.29 s | 213.27 s |
| Previous Mojo Q5_K | 1,039 ms | 9.21 tok/s | 7.91 s | 204.79 s |
| Mojo candidate | 1,266 ms | 9.54 tok/s | 7.90 s | 202.41 s |

All 96 requests reached 64 tokens. For each conversation, every engine and repeat produced the same UTF-8 text hash. Sixteen of 24 decode rates improved against stock. The mean percentage gain for each chat was positive in all 12 cases. Complete request time was much less consistent.

| Candidate against | Paired time saved | 95% interval | Wins in 24 pairs | Faster in both orders | Paired decode gain |
|---|---:|---:|---:|---:|---:|
| Stock | 1.66% | +0.46 to +6.31% | 15 | 3/12 | 4.54% |
| Native | 5.68% | +2.82 to +7.15% | 19 | 7/12 | 7.85% |
| Previous Q5_K | 1.35% | −1.63 to +5.28% | 15 | 4/12 | 2.59% |

Against stock, the candidate won nine of twelve chat averages. The median saved was 2.47% with stock first and 2.98% with the candidate first. Only the French biology question averaged a double-digit gain. That result combined 18.15% and 2.35% savings.

![First text and remaining time saved on each chat](stages.png)

Summed over the 24 stock comparisons, the candidate saved **6.90 s after first text** but took **3.07 s extra to reach first text**, leaving **3.83 s saved**. Server-reported prompt processing accounted for 2.36 s of the extra 3.07 s. Two requests explain most of the variation. The first guitar and eulogy runs together cost an extra 3.34 s to first text. Six chats averaged a faster start and six a slower one. We cannot attribute those stalls to the single-position kernels.

The [load samples](load.txt) show a one-minute load average of 98.68 early in Q4 and 2.07 at the end. Keeping every request, the first pass took 106.85 s for stock and 106.94 s for the candidate. On the second pass the same totals were 99.39 s and 95.47 s. The paired median decode gain fell from 5.04% to 1.94%. The two chronological passes differ from grouping by which engine ran first. Neither split supports a consistent 10% saving.

A simple budget illustrates the scale of the goal. Stock spent 165.36 of 206.24 seconds after first text. With unchanged prompt time, saving 10% of that suite total would need about **14.2% higher decode throughput**. The promotion rule is stricter because it also checks individual chats and run order.

Seven English conversations, two French, one Spanish, one Russian and one Italian came from [OpenAssistant validation](https://huggingface.co/datasets/OpenAssistant/oasst1). Six include the preceding user and assistant turns. I selected reviewed, non-synthetic histories by topic. This small set does not represent all chats. None of their message IDs appeared in the [previous 16](../solo/sources.json) or [previous eight](../step/fresh-sources.json). The [input manifest](sources.json) fixes their IDs and text digest. No held-out timing enters the choice of kernels.

Stock rendered 19–419 input tokens per conversation. Servers received the same input IDs at temperature zero, with thinking and prefix reuse disabled, a 4,096-token context and a 64-token generation limit. All four Q4 servers stayed resident. The same unrelated prompt warmed each engine before timing. One client sent requests serially. The starting engine rotated by one position for each chat. The second run reversed the engine order for that chat. The client clock covers the complete stream, excluding server startup. First text is the first nonempty chunk. Decode pools tokens after the first over the corresponding remaining time.

For a pair, time saved is `100 × (1 − candidate time / control time)`. Average the two order-specific percentages for each chat and take the median across 12 chats. The 95% interval uses 10,000 bootstrap resamples of chats with both observations kept together. It does not capture changes of hardware or systematic machine load. Raw medians and paired comparisons answer different questions. The [fixed 10% goal](program.md) requires the median, both orders and at least ten chat averages to clear 10%.

[Q4 request timings](q4-requests.jsonl) · [Paired results](q4.json)

## How the search narrowed the choices

![Recurrent output and FFN screen and repeat](kernels.png)

The [native profile](profile.json) averaged 20.80 ms for recurrent output and 28.63 ms for gate/up over 64 synchronized decode positions. They occupied 16.2% and 22.3% of that trace. Each ordinary position traverses 173.0 MB of Q5_K output weights across 24 recurrent layers and 849.3 MB of Q4_K gate/up weights across 32 layers. These are logical sizes from the mapped tensors. No DRAM hardware counter was used. The profiler introduces waits and includes adjacent work.

The [Mojo kernels](../../experiments/fuse_air.mojo) run through a [Metal overlay](../../experiments/build_fuse.mjs) with [shape checks](../../experiments/fuse_check.inc). The [loop](../../experiments/fuse_search.mjs) runs independent caches on the same forced token sequence and rotates evaluation order after each token. Each trial changes one part of the earlier Q5_K configuration. The [recurrent screen](recurrent.json) and [FFN screen](ffn.json) each used 20 positions after two warm positions for explanation and editing. The [confirmation](confirm.json) used extraction and configuration, with a new control and the strongest trial from each family.

* **Gated normalization** uses one 32-lane group per 128-value head. Each lane loads four activations, four learned scales and four gate inputs. RMS, scaling, SiLU and multiplication share one dispatch. Calling Apple AIR sum and reciprocal square root directly from Mojo saved 5.57% in screening and 4.56% on repeat (25/40 wins). This is an intermediate-code optimization. It makes no claim about native GPU instruction count.
* **Output projection** reuses activations across two output rows and folds the residual into the final store. It saved 2.51% and 5.14% in the same recurrent group (23/40 on repeat). The two savings cannot be added.
* **FFN gate/up** varied how adjacent lane groups divide the two matrices and how many rows share inputs. The [generated AIR](air.tsv) shows that a two-row tile went from 20 shuffle call sites to four sum calls. That version lost 3.46%. The best screen result lost 2.68%, then saved 6.39% in confirmation. The rule required a positive median on both splits. The candidate retains native FFN.

After the chat runs I [retested the frozen combination](repeat.json) against the previous Q5_K path with alternating order, using 24 measured positions on each of the four calibration tasks. This diagnostic was added after seeing substantial system load during screening. It did not change the selection rule.

| Candidate vs Q5_K alone | Median time saved | Faster positions | Q5_K first | Candidate first |
|---|---:|---:|---:|---:|
| Whole decode step without profiling callbacks | −0.30% | 47/96 | −0.51% | +0.99% |
| Synchronized recurrent output group | −2.48% | 44/96 | −3.17% | −1.73% |

The initial group gains did not hold for the combination. We cannot credit the improvement over stock to the new fusions. The next experiment should isolate one change at a time against the Q5_K control without profiling waits, then verify the strongest change on new chats. For gate/up, test the cost of reading and unpacking the 849 MB of weights before spending more time on the final reduction.

## Correctness and real MTP shutdown

Across the [initial five configurations](checks.json) and [selected combination](parity.json), all 153 full 248,320-element logit comparisons agreed with the native greedy winner. Peak absolute error was 0.001554 or less and maximum relative L2 error was below 0.000084. The short [HTTP smoke check](http.txt) counted 72 launches of each selected kernel over three ordinary positions.

The first live MTP test returned the expected 512-token answer but [missed all 11,952 normalization launches](before-halt.json). The [Metal trace](before-graph.txt) showed cache copies interleaved with the operations required by the fusion. In the [experimental MTP graph](../../experiments/build_shortlist.mjs), the independent gate projection is now expanded before normalization for a single 4,096-wide gate. ggml still orders and allocates the cache operations. The ordinary four-way chat test runs without this MTP change.

The [second live test](halt.json) accepted two of 24 drafts, shut down, and matched all 498 subsequent ordinary inputs and the complete Arabic answer. Every one of the 24 recurrent layers dispatched all three selected kernels on all 498 steps, for 11,952 launches of each kernel. This covers the earlier near-tie at position 259. It does not guarantee bit-exact logits or greedy agreement elsewhere. Traces are for correctness only.

## Separate BF16 control

![Reversed BF16 runs against MAX](bf-chats.png)

**MAX won 23 of 24 requests.** The first block overlapped compilation and changing system load. In the quieter second block, native reached first text 360 ms sooner by the raw medians. MAX decoded 25% more tokens per second by pooled rates and finished first on all twelve chats. Native took 15.30% longer at the paired median in that block.

| Block and engine | Median first text | Pooled decode | Median request | Total for 12 |
|---|---:|---:|---:|---:|
| 1 · MAX first | 1,773 ms | 3.40 tok/s | 20.32 s | 253.32 s |
| 1 · Native second | 2,434 ms | 1.69 tok/s | 45.52 s | 493.18 s |
| 2 · Native first | 1,211 ms | 3.96 tok/s | 17.20 s | 211.73 s |
| 2 · MAX second | 1,572 ms | 4.95 tok/s | 14.27 s | 175.24 s |

All 48 replies reached 64 tokens. Each engine reproduced its own answers exactly in the second block. Only the guitar, eulogy and heating chats matched across engines, or 6/24 pairs. Native took 14.10% longer at the second-block median on those three matching chats. The first block gave a much larger 133.25% native penalty across all 12. Combining the blocks would hide that difference. This test establishes a BF16 throughput advantage for MAX in these runs. It cannot isolate the cause or establish equivalent answer quality.

The local MAX 26.7.0 installation [rejected Q4_K](../4b-conversation/max.txt). This control uses its GPU overlap pipeline with BF16 safetensors and our native BF16 GGUF. The two servers run one at a time with prefix caching off. Input IDs round-trip through MAX’s tokenizer, and every echoed prompt ID must match. No experimental quantized kernel or speculative decoding is active. Each server processed all 12 chats. The second block reversed engine order and prompt order. The Q4 tests ran between blocks.

[BF16 timing rows](bf-requests.jsonl) · [Per-chat comparison](bf.json) · [Recorded system load](load.txt)
