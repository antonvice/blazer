# Qwen3.5-4B on M4 · Fused Q4_K and adaptive MTP

**Use fixed depth three for throughput on these short chats. Use ordinary decoding if earlier text is the priority.** Adaptive MTP reduced the number of proposals but sometimes cost an extra pass through the 4B target. The fused Mojo kernel reproduced stock values and ran slower. All new paths are opt-in.

```sh
./qwen run --fresh --mtp-compact --mtp-tokens 3 --tokens 64 "How do I plan a small picnic?"
./qwen run --fresh --mtp-adaptive --tokens 64 "How do I plan a small picnic?"
./qwen serve --fresh --mtp-adaptive --port 8080
```

The adaptive cap defaults to three. `--mtp-tokens 2` limits it to two. The original compact preset still defaults to one. [CLI smoke tests](cli.json) covered plain generation, the original compact default and the adaptive cap of two. Leave out `--fresh` for server prompt reuse. These experiments use independent requests with no prefix hits.

[Build and reproduce](REPRODUCE.md) · [Raw streamed requests](requests.jsonl) · [Paired results](summary.json) · [Rendered inputs and IDs](inputs.json) · [Policy and dispatch checks](policy.json) · [Matrix results](kernel.json)

## 12 new prompts on Q4_K_M

I froze [the prompts](../../experiments/adaptive_prompts.json) before implementing the policy or seeing any replies. They include everyday explanations, short writing, two follow-ups, JavaScript, Spanish and Chinese. Each conversation ran once in each of three orders against the public CLI servers and a tuned unmodified llama.cpp server. This gives **36 matched comparisons per pair of engines**, with 12 distinct prompts. Each MTP path matched the stock response text in 36/36 cases.

![Q4 medians and paired improvements](q4.png)

Fixed depth three won **both** first visible text and generation speed against stock on **14/36** requests. Adaptive did so on **10/36**. A positive throughput result does not imply an earlier first word. Fixed depth three won 31/36 on total time. Adaptive won 32/36, with a smaller median improvement. Against fixed depth three directly, adaptive finished earlier only 16/36 times.

| Paired changes | First text | Decode rate | Full time |
|---|---:|---:|---:|
| Fixed three | +2.98% | +42.86% | −24.53% |
| Adaptive | +5.99% | +37.21% | −21.25% |
| Adaptive relative to fixed three | −0.11% | −2.19% | +0.49% |

**How sensitive was that result?** Removing one prompt at a time left fixed-depth time savings of 21.0–26.5% and adaptive savings of 15.6–22.0%. The direct comparison left adaptive 0.02–2.11% slower. The differences between rounds were larger than the overall gap between the MTP policies.

| Order rotation | Stock median tok/s | Fixed time saved vs stock | Adaptive time saved vs stock | Adaptive time saved vs fixed |
|---|---:|---:|---:|---:|
| 1 | 5.28 | 26.65% | 26.91% | 1.09% |
| 2 | 5.31 | 19.10% | 22.88% | −1.67% |
| 3 | 9.33 | 24.75% | 15.48% | −6.47% |

![Adaptive MTP by prompt](prompts.png)

## Why fewer draft tokens did not buy a clear speedup

The [Mojo controller](../../experiments/adaptive.mojo) starts each sequence with the equivalent of one and two accepted tokens on the previous two passes. On the compact head, a total of zero accepted tokens gives depth one, one or two gives depth two, and three or more gives depth three. The more expensive full vocabulary limits the choice to one or two. The caller's remaining token budget and configured maximum always cap that decision.

The [backend overlay](../../experiments/build_adaptive.mjs) stops inside the MTP generation loop. A limit applied only to the returned proposals could still launch the unwanted GPU passes. The target checks every proposed prefix using the full vocabulary. Speculative acceptance, cache rollback and the existing fallback from the 65,536-token draft subset remain with the backend.

| Q4 total over 36 requests | Proposals reported | Accepted | Accepted fraction | Target passes after prefill |
|---|---:|---:|---:|---:|
| Fixed three | 936 | 489 | 52.2% | 339 |
| Adaptive | 819 | 474 | 57.9% | 354 |

The adaptive path proposed 12.5% fewer tokens. It retained 15 fewer predictions, costing 15 more target passes. With 24 output tokens per request, the target supplies the first token during prefill. Subtract accepted drafts from the remaining 828 tokens to obtain the pass counts. Fixed counts are the proposals delivered to verification, which may already be truncated at the end of a request.

The budgets of 1, 2 and 3 occurred 42, 141 and 165 times respectively. The policy reduced 144 of 348 eligible budgets below the cap that the remaining length allowed. Six remaining single-token passes had no room for drafts. [The validator](../../experiments/adaptive_stats.mjs) checks the reset on each request, replays every budget and reconciles proposals and accepted counts. Each trace tuple records the last two accept counts packed in four bits, full-head selection, length cap and chosen width.

## A fused Mojo GPU multiply

The [Mojo kernel](../../experiments/fused_air.mojo) reads GGUF Q4_K blocks directly. It reconstructs the two sets of six-bit scales and minima for each 64-weight group, unpacks the nibbles, converts the resulting weights and activations to half precision, and uses Apple's 8 × 8 SIMD-group matrix instruction with FP32 accumulation. The tile shares inputs across output channels and weights across prompt tokens. It needs no resident FP16 copy. Each gate or up projection runs separately. SwiGLU and the down projection remain unchanged.

I verified the matrix instruction signature against the local Apple Metal compiler. The AIR entry point and fragment layout are specific to this M4 and Mojo toolchain. The [guard](../../experiments/prompt_dispatch.inc) limits dispatch to named contiguous Q4_K gate and up weights of shape 9,216 × 2,560 with matching dense F32 input and output, supported precision and 32–512 prompt tokens. The stock backend handles short verification batches, unsupported precision and other operators.

The pinned [Metal matrix kernel](https://github.com/unslothai/llama.cpp/blob/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a/ggml/src/ggml-metal/kernels/mul_mm.metal) already dequantizes inside its multiply. It shares tiles through threadgroup memory. Our versions work directly in SIMD-group registers. The performance difference is measured. Its cause has not been isolated with hardware counters.

* All four tiles agreed exactly with the stock output on the captured first-layer gate at 32, 33, 48, 65, 112 and 512 tokens. The tests also verified that lengths 31 and 513 skipped the custom kernel. Odd lengths exercise partially occupied tiles. Inputs were deterministic synthetic activations and real weights.
* The screen ran 225 timed graphs across 15 rotations, five implementations and three lengths. The 16-channel × 32-token tile had the best median paired ratio among Mojo candidates. It took **54.2%, 56.0% and 69.9% longer** than stock at 48, 112 and 512 tokens respectively. It won three of 45 pairs.
* The full model reproduced every byte of the 248,320 final logits in all 12 comparisons at 48, 112 and 512 tokens. This covers two ordinary and two synchronized diagnostic passes per input. The full-model check selects only the last position for scoring, so the last FFN block uses the stock short-batch path. This check does not establish long-generation or recurrent-state parity.

## Does the first word arrive sooner?

The primary tests kept the regular prompt kernels. In a separate screen I ran four previously used chats, four orders, six generated tokens and four adaptive servers. Each change was tested on its own. All 16 pairs per variant matched their adaptive controls in text and counts of proposed and accepted tokens.

| Prompt change against adaptive control | First text | Earlier | Full time |
|---|---:|---:|---:|
| Stream before draft cache submission | −0.22% | 8/16 | −1.76% |
| Submit the first 64 graph nodes early | −2.04% | 8/16 | −0.43% |
| Fused Mojo 16 × 32 | +15.53% | 3/16 | +7.45% |

The [streaming experiment](../../experiments/q6_first.mjs) emits the first verified token before submitting draft cache work on eligible fresh single-batch requests. The [Metal submission experiment](../../experiments/build_prompt.mjs) changes the first chunk from 256 nodes to 64, retaining fusion boundaries and the regular size for later chunks. The kernel server logged 64 distinct gate and up dispatches per prompt across all 32 layers, including the warm-up. That is 1,088 fused dispatches. Trace logging itself can affect the measured timings.

![Fused projection and first-text tests](fused.png)

The two scheduling changes each won only half the comparisons. Keep all three paths experimental. The useful next kernel test is shared activation tiles across SIMD groups. The useful next policy test is whether fewer proposals still help when a rejected token requires another costly pass through the target.

## BF16 and Modular MAX

The local MAX 26.7.0 build [rejected the Q4_K target](../4b-conversation/max.txt). I used the original BF16 Qwen3.5-4B shards on MAX GPU 0 with its overlap scheduler, and the BF16 GGUF conversion of those weights for stock and native. Some GGUF tensors retain F32 precision. **Only our adaptive run adds a separate Q4_K_M draft model.** This compares the systems as configured. It cannot attribute an advantage to the Mojo graph, the controller or the GPU kernels separately. The experimental fused kernel is off here and in the main Q4 comparison.

Each engine ran alone over the 12 prompts, first stock → MAX → adaptive, then adaptive → MAX → stock. All MAX input token IDs matched the rendered prompts. MAX diverged from the other engines on JavaScript sorting and office message rewriting in both blocks. The complete data include both tasks and two unusually slow reverse-order MAX responses, the coffee follow-up (28.64 s) and fox story (17.97 s).

Across the 24 pairs against MAX, adaptive generation ran **30.52% faster** (19 wins) and complete replies took **19.37% less time** (20 wins). First visible text came **8.74% sooner** (16 wins). Both metrics improved on 14/24. Restricting to the 20 identical text prefixes reduced the total saving to 17.48% with 16 wins, and the decode gain to 21.55% with 15 wins. This is a sensitivity check on the same data.

| BF16 target | First text | Decode rate | Complete time | Text matches vs stock |
|---|---:|---:|---:|---:|
| Stock llama.cpp | 1,029 ms | 2.43 tok/s | 10.49 s | 24/24 |
| MAX | 1,075 ms | 3.80 tok/s | 7.26 s | 20/24 |
| Adaptive MTP | 1,085 ms | 4.67 tok/s | 6.04 s | 24/24 |

The table contains independent engine medians. The paired first-text result against MAX reverses the small difference between those medians. Adaptive won first text 10/12 times in the forward order and 6/12 times in reverse. Calling that a consistent latency win would overstate the evidence. Against stock, adaptive improved decode 95.06% and finished 43.69% sooner in the median pair. It won both decode and total time in all 24 pairs. First text took 2.35% longer with 10 wins. The extra draft model is important here. A BF16 fixed-depth control would be needed to isolate the contribution of the controller.

![BF16 engine measurements with run order markers](bf16.png)

## Scope and controls

* Apple M4, 32 GiB unified memory. Stock is the [unmodified pinned Unsloth llama.cpp fork](https://github.com/unslothai/llama.cpp/tree/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a), with the same GPU, four CPU threads, flash attention on, 4,096 context, one slot, no checkpoints and no prompt reuse. The native engine builds a Mojo model graph on the pinned llama.cpp backend, including its Metal runtime, tokenizer, sampler and HTTP server. [Model fingerprints](../q6/models.txt) · [Source and result checksums](sha256.txt)
* Greedy streamed completions with thinking disabled. One active request at a time on loopback. A separate eight-token warm-up per server is excluded. Each new prompt has 40–96 input tokens and exactly 24 output tokens. This measures short reply prefixes. Cold model load, long conversations, stochastic sampling and answer quality are outside the test.
* Time to first text runs from client request start to the first nonempty stream chunk. A chunk can contain more than one token. Decode rate uses output tokens minus one, divided by time after that chunk. Total time ends at stream completion. Paired changes are medians of individual ratios within prompt and run. A ratio of engine medians can differ. No timed outliers were removed.
* This was a shared Mac. Two unrelated llama.cpp services were resident during the main Q4 run. Swap in use was roughly 13 GB in that run and 16.5 GB in the separate latency screen. The main Q4 runs had three servers resident, each taking every order position per prompt. Policy logging was enabled on adaptive. Some CPU compilation overlapped the first BF16 stock and MAX runs. The reverse block ran without those builds. Order sensitivity and different token sequences limit the BF16 comparison.
