# Qwen3.5-4B on M4 · ordinary decoding after MTP

**Keep the current default.** The new Mojo kernel cut isolated gate/up time by 4.4% in a fresh measurement. On 16 real chats the median paired saving against stock was **1.44%**, with a 95% bootstrap interval from **3.06% slower to 2.20% faster**. Nine chats improved. None saved 10% over three runs at the median. Stock took 0.89 s less time across the entire set. There is no consistent 10% advantage here.

![Q4_K_M per-chat paired results](chats.png)

## Real chats at Q4_K_M

| Engine | Median first text | Pooled decode | Median request | All 48 |
|---|---:|---:|---:|---:|
| Stock llama.cpp | 751 ms | 11.60 tok/s | 6.17 s | 301.63 s |
| Existing native build | 725 ms | 11.43 tok/s | 6.30 s | 306.85 s |
| Native with Mojo FFN | 759 ms | 11.59 tok/s | 6.21 s | 302.52 s |

“Stock” is the unmodified [pinned Unsloth llama.cpp fork](../../engine/models.json) at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. The native build uses that runtime. The last row loads an experimental ggml Metal library into the native server. All three used the same Q4_K_M GGUF and ordinary greedy generation. This isolates single-position decoding without varying draft acceptance. The separate MTP trace below checks that the new kernel also runs after actual shutdown.

* **Against stock**, Mojo won 26/48 pairs. Four saved at least 10%. Three chats were faster in every repeat. The median paired decode gain was 1.06% and time to first text was 0.82% longer. Only one chat's median decode rate rose by 10% or more.
* **Against the existing build**, Mojo won 29/48 pairs and saved 1.80% at the median across chats. Its 95% interval spans 3.44% slower to 4.12% faster. Its paired decode gain was 0.60%.
* **Correctness** held across all 144 requests. Within each chat all nine answer hashes matched. All replies reached the 64-token limit. This checks greedy text on these examples. It does not establish identical logits or all-context parity.

The [public inputs](sources.json) are eight opening questions and eight follow-ups with their original two-message histories, each from a different [OpenAssistant OASST1 validation](https://huggingface.co/datasets/OpenAssistant/oasst1) conversation. We hand-selected English topics before kernel tuning. The stock renderer produced 22–256 input tokens with thinking off. We streamed identical token IDs over localhost with a 4,096-token context, one active request, no prefix reuse, a separate warm-up and all three Q4 servers resident. There was roughly 10 GiB of system swap in use at both ends of the run. These are measurements on a working 32 GiB MacBook Air, with no guarantee of fixed clocks or an idle system.

Each engine occupied each position once per chat. For each pair, time saved is `100 × (1 − candidate_ms / reference_ms)`. Take the median within each chat, then across chats. The threshold is at least 10% less end-to-end elapsed time. The intervals resample 16 chats with their repeats together 10,000 times. They describe variability within this sample. The aggregate time sums raw seconds, so large losses can outweigh several small wins. Decode pools tokens after the first over elapsed time after first streamed text. The tables show separate engine medians, which need not agree with the direction of paired changes.

[Raw Q4 timing rows](q4-requests.jsonl) · [Paired statistics](q4-summary.json) · [Run script](../../experiments/solo_chat.sh)

## After MTP stops

The [instrumented server](../../experiments/build_solo_profile.mjs) ran the existing Arabic story prompt from the [long-response set](../long50/inputs.json), 82 input tokens and 512 output tokens. We compared ordinary decoding with the installed smart MTP policy, both on the same instrumented native runtime. MTP tried three ordinary steps and eight verification passes. It accepted 2 of 24 predictions and stopped. Each verification pass includes a committed token. The next position was 95.

All four runs returned identical text. At positions 95–592, **all 498 input tokens matched**. Each step used a single target position. Both the draft and acceptance/trim timers stayed at zero. The runs below had no per-layer synchronization.

| Same 498 positions | Mean step | Inside target | Remainder | Logical weight rate |
|---|---:|---:|---:|---:|
| Ordinary from start | 89.69 ms | 89.61 ms | 0.084 ms | 30.4 GB/s |
| After MTP shutdown | 91.48 ms | 91.40 ms | 0.087 ms | 29.8 GB/s |

One plain run followed by one MTP run cannot establish a 2% slowdown. The remainder covers server work inside the step timer, including sampling and instrumentation. The target timer includes all work through target synchronization. Extra work inside that graph can still matter.

The [replay diagnostic](replay.json) repeated the story and the first four public conversations with a 64-token limit. It read the number of pending inputs from all 24 recurrent layers at each step. MTP stopped on the story and the AI forecast. Their first ordinary steps consumed two pending tokens and one respectively. All **79 subsequent steps** consumed zero. The other three chats kept drafting. All four chat answers matched the corresponding Q4 controls. This measures the replay count. The surrounding graph operations may still cost time. Diagnostic timings are excluded.

![Measured layer time and equivalent weight traffic](profile.png)

The [separate callback profile](../../experiments/solo_profile.inc) sampled positions 192–199 and 512–519. Each sampled step synchronized after 24 recurrent blocks, 8 attention blocks, 32 gate/up activations, 32 down projections with residuals and the vocabulary projection. These barriers inflate the measured time. The chart shows fractions of those measured intervals, including adjacent normalization and graph work. The two FFN stages accounted for **50.1% after shutdown** and 54.6% with speculation disabled. The largest single group after shutdown was the recurrent path at 33.0%.

Each single-token graph used 2.726 GB of quantized matrix operands. Gate and up together accounted for 849.35 MB, all Q4_K. Down added 521.99 MB, including 212.34 MB of Q4_K. Recurrent and attention blocks used 833.31 MB combined, and the output head used 521.47 MB. The rates above divide logical bytes by mean target time. Hardware DRAM transactions and cache hits were not measured.

## Mojo GPU results

The [Mojo kernel](../../experiments/solo_air.mojo) reads the original GGUF blocks directly, combines the two projections and applies SwiGLU. For each superblock it reuses the scale header across both halves and the input sums across both projections. The [Metal overlay](../../experiments/build_solo.mjs) binds the device addresses on the existing encoder. Only eligible single-position Q4_K pairs of shape 9,216 × 2,560 use the new path. The MTP head, down projection and four-position verification remain unchanged. It requires no additional model copy or conversion. The [graph check](guard.txt) recorded one Mojo dispatch for an eligible one-position input and zero for a required intermediate or a two-position input.

The [operator test](../../experiments/solo_bench.cpp) streams all 32 actual layer pairs through one graph. It rotates 16 activation vectors from four earlier prompts. These independent branches represent the weight volume but omit the dependencies between successive model layers. Timings include dispatch and completion. The reference is the existing Metal backend with the new fusion disabled. Three untimed warm-up cycles precede each screen. A separate trace verified 96 launches per candidate and none for the control. Every layer was checked against Metal. Peak absolute error was at most 9.54 × 10⁻⁷ and maximum relative L2 error was below 6.1 × 10⁻⁷ across the screens.

| Operator test | Selected configuration | Paired median time saved | Pairs won |
|---|---|---:|---:|
| [Eight byte and word layouts](masks.json) | 8 bytes, 16-bit masks, one row | +3.58% | 19/27 |
| Fresh check | Same | −4.57% | 19/48 |
| [Nine workgroup configurations](micro.json) | Split, 64 threads | +3.26% | 50/80 |
| Fresh check | Same | **+4.40%** | **29/48** |

The first layout assigns all 32 lanes to one row. The last of its three iterations has work for only 16 lanes. The second screen tested groups of 32, 64 and 128 threads with one row, two rows, or two independent half groups. Each half group handles two of the ten superblocks per iteration for five full iterations. Two masked reductions keep neighboring rows separate. The selected 64-thread group produces four output values.

The second confirmation measured 22.96 ms for Metal versus 21.93 ms for Mojo across all gate/up pairs, equivalent to 37.0 versus 38.7 GB/s. The middle half of the paired changes ranged from roughly 7% slower to 10% faster. A [standalone Mojo checksum](../../experiments/solo_read.mojo) reached 95.6 GB/s at the same input volume, with a single dispatch, no dequantization and no FFN math. That is a separate workload. It cannot establish how much bandwidth inference can recover. The earlier absolute timings varied substantially with run order.

**Impact on a whole token.** If the 28.5% gate/up share from the synchronized trace carried over exactly, a 4.4% saving there would cut decode time by about 1.3%. A 10% decode saving from that stage alone would take about a 35% reduction in its elapsed time. Both are estimates. The full chat test above measures the actual effect.

The [integration trace](integration.json) repeated the 512-token story with the selected Mojo kernel. The full output matched. All 498 ordinary positions after shutdown dispatched Mojo on all 32 layers, or 15,936 launches. No four-position verification pass dispatched this kernel. This traced request is excluded from the latency results.

## Separate BF16 comparison with Modular MAX

![Matched precision comparison with MAX](max.png)

The [installed MAX build rejected Q4_K](../4b-conversation/max.txt). We compared ordinary BF16 decoding on the same 16 chat histories. MAX 26.7.0 used the original BF16 safetensors, its overlap scheduler and GPU 0. Our build used the BF16 GGUF on Metal. Neither side used MTP or the experimental quantized kernel. One server ran at a time, MAX first for the first eight chats and second for the remaining eight. Every prompt ID echoed by MAX matched. All 32 requests generated 64 tokens.

| Engine | Median first text | Pooled decode | Median request | All 16 |
|---|---:|---:|---:|---:|
| MAX BF16 | 1,520 ms | 4.28 tok/s | 16.48 s | 262.52 s |
| Native BF16 | 929 ms | 4.76 tok/s | 14.22 s | 227.49 s |

Our build finished sooner on all 16, saving **9.95%** at the paired median. Seven cleared 10%. Eight answers matched byte for byte and their median saving was 10.74%. Median paired decode gain was 7.05%. One run per chat and different generated text on eight tasks limit the conclusion. This result says nothing about the speed of the Q4 kernel.

[BF16 measurements](bf-requests.jsonl) · [Paired BF16 statistics](bf-summary.json) · [Step and group timings](profile.json) · [Reproduction](REPRODUCE.md)

## Where to spend the next experiment

Keep the Mojo variant opt-in to this experiment. Measure the recurrent path and the mixed Q4_K/Q6_K down projection next. The former is the largest measured group after shutdown. For the latter, test fusing the residual add with the down projection while streaming different weights for each layer. Use the same two controls and require an independent whole-chat improvement before changing the CLI.

[Machine and binary records](environment.txt) · [Model hashes](weights.sha256) · [Graph fallback check](guard.txt)
