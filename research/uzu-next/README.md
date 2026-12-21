# Qwen3.5-4B-S on M4, round two

[Reproduce](REPRODUCE.md) · [Corrected HTTP requests](corrected/chats.jsonl) · [Server log](corrected/server.log) · [Initial run](chats.jsonl) · [Statistics](stats.json) · [First study](../uzu/README.md)

## What changed in the CLI

**Use the 32-token single-pass prompt tile on this M4. Uzu still wins most chats.** The `mirai` CLI now selects this tile and keeps expanded two-row Mojo decode. The JSON research worker keeps its 16-token control unless given `"batch":32`. The GGUF engine and server are unchanged. Generation still uses a 512-token total limit. The command below uses the [prepared model](../uzu/REPRODUCE.md).

```bash
./qwen mirai "How to start learning guitar and become a master at it?" 16
LAB_KV8=1 ./qwen mirai "How to start learning guitar and become a master at it?" 16
```

The second command opts into rotated INT8 attention. This was the closest numerical match. The chart below measures the first command's arithmetic.

![Corrected comparison](corrected/results.png)

In the [single-token test](prefill.jsonl) the 32-token single pass won 11/12 pairs with 12/12 first tokens unchanged. The median per-chat reduction in latency was 19.5%. The same prompts were reused for the [full comparison](corrected/chats.jsonl) with [Uzu](corrected/server.log). This was a follow-up on familiar prompts after the initial split experiment failed. Each run included prompt processing and a 16-token reply. Both of our arms used the same revised arithmetic.

| Corrected run | Backend first token | Complete HTTP request | Exact text vs Uzu |
|---|---:|---:|---:|
| Uzu 0.7.5 | 0.685 s | 2.829 s | — |
| Lab 16 | 1.401 s | 3.891 s | 6/12 |
| Lab 32 | 0.969 s | 3.425 s | 6/12 |

* Against Lab 16, Lab 32 won 11/12 first-token comparisons and 8/12 full requests, with identical text in all 12 pairs. The median per-chat savings were **16.1%** for the first token (95% bootstrap interval 6.3% to 34.2%) and **9.7%** for complete requests (−2.8% to 17.4%). The evidence for the full request is weaker.
* Against Uzu, Lab 32 won 1/12 first-token comparisons and 2/12 complete requests. It won one of the six complete requests with identical responses. Neither lab path beat Uzu twice on the same chat for full time. The 32-token arm's median per-chat request time was 25.2% higher.
* The pooled medians in the table and the medians of paired percentage changes answer different questions. Use comparisons within each session. Stock Uzu's own timings varied substantially between sessions.

## Isolating the first difference

The [trace patch](../../experiments/uzu_trace.patch) samples the 0.7.5 source build before scratch buffers are reused. We checked that the instrumented build reproduced the release's 16-token guitar text. It never supplied a scored timing. The [comparison](../../experiments/trellis_diff.mjs) checks token IDs, compares signed bytes exactly, rounds float activations to BF16 with ties to even, and compares recurrent states as FP32. Raw activations and model buffers stay in the local cache.

On the [original shared 16-token prefix](parity.json) the first mismatch was at zero-based token 11, channel 1,618 of layer zero’s recurrent input projection. The lab returned 0.33203125 and Uzu returned 0.333984375. Three of 197,632 entries differed. The 24 prompt IDs, the sampled embeddings, RMS normalization, signed inputs, activation scales and four group sums agreed. Moving to a 32-token tile let us compare **all 24 input positions** against Uzu, including the state after the entire prompt.

| Change on the 24-token trace | Input projection | Gated output | Output projection | FFN up | FFN down |
|---|---:|---:|---:|---:|---:|
| [Original arithmetic](before.json) | 5 | 31,167 | 53,564 | 398,821 | 56,063 |
| [Sum integer column groups first](offset.json) | 0 | 31,162 | 53,564 | 398,821 | 56,063 |
| [Round before the norm gate](fixed.json) | 0 | 4 | 2,218 | 36,899 | 6,357 |
| [Match state update order](ordered.json) | 0 | 0 | 1 | 7,418 | 2,006 |
| [One scaling order everywhere](scaled.json) | 2 | 19 | 1,516 | 15,282 | 3,645 |
| [Row first on reductions](final.json) | 0 | 0 | 0 | 0 | 1 |
| [Activation first on reductions](reduce.json) | 0 | 0 | 0 | 0 | 0 |
| [Single pass, 32-token tile](wide.json) | 0 | 0 | 0 | 0 | 0 |

Cells count differing BF16 values. The uniform scaling and row-first variants were also checked [without](unsplit.json) [splitting](direct.json). A single rounding difference can change a later dynamic scale and alter thousands of outputs.

* The [reference projection](https://github.com/trymirai/uzu/blob/0.7.5/crates/uzu-engine/src/backends/metal/kernel/matmul/gemm/gemm_trellis.metal) takes four column sums before adding the codebook offset. We had accumulated one floating product per element.
* In [Uzu prefill](https://github.com/trymirai/uzu/blob/0.7.5/crates/uzu-engine/src/backends/metal/kernel/gdn/prefill.metal) each lane handles four contiguous state entries, decays the state before retrieval, then projects the updated state. A BF16 store precedes the [normalization gate](https://github.com/trymirai/uzu/blob/0.7.5/crates/uzu-engine/src/backends/metal/kernel/gdn/norm_gate.metal). Keeping the intermediate in FP32 changed the answer. We retained the existing [single-token algebra](https://github.com/trymirai/uzu/blob/0.7.5/crates/uzu-engine/src/backends/metal/kernel/gdn/update.metal).
* The FP32 state moved from 249,770 unequal entries (maximum difference 4.77×10⁻⁷) to exact agreement on all 524,288. That alone left one output differing at position 14, channel 802.
* The [CPU replay](../../experiments/trellis_scale.cpp) tried six legal FP32 orders against [the captured reference](scales.jsonl). Each array lists row scale first, activation scale first, then pre-multiplied scales. Matching this M4 trace took FMA for the offset, then activation first on the 2,560-wide residual outputs and pre-multiplied scales on the other two projections. The [Uzu planner](https://github.com/trymirai/uzu/blob/0.7.5/crates/uzu-engine/src/backends/metal/kernel/matmul/gemm/selection.rs) chooses reduction kernels by shape. This ordering is an empirical match for the pinned checkpoint and toolchain, with no claim about other models.

The successful 24-token runs compared 1,883,136 entries at 13 boundaries, plus 24 activation scales, 96 group sums and the recurrent state. These checks include the signed input of each projection. They do not cover later attention, final logits or the full decode loop.

### The next divergence is in attention

The first **three recurrent layers** matched on the [24-token guitar](deep-0.json) and [19-token sphere](sphere-0.json) prompts. Each of the six layer traces compares 13 output buffers and a 524,288-element FP32 recurrent state. Additional evidence covers guitar [layers one](deep-1.json) and [two](deep-2.json) and sphere [layers one](sphere-1.json) and [two](sphere-2.json). All 3,145,728 state values matched. These are exact checks on two prompts.

The [fourth block](deep-3.json) still agreed through the combined QKV and gate projection. Its attention output differed at token 0, channel 0 on both prompts. At that token there is only one visible value, so attention over competing keys cannot explain it. [Uzu rotates and quantizes Q, K and V](https://github.com/trymirai/uzu/blob/0.7.5/crates/uzu-engine/src/backends/metal/kernel/attention/prepare.metal), then [inverts the transform before gating](https://github.com/trymirai/uzu/blob/0.7.5/crates/uzu-engine/src/backends/metal/kernel/attention/vector.metal). The original lab implementation kept the normalized activations in float storage.

| Attention variant | Guitar unequal / 98,304 | Sphere unequal / 77,824 | Exact 16-token replies |
|---|---:|---:|---:|
| [Original](deep-3.json) [float cache](sphere-3.json) | 75,894 | 61,590 | 3/6 |
| [Quantize and](kv8-deep.json) [expand](kv8-sphere.json) | 16 | 19 | [4/6](kv8.jsonl) |
| [Packed](packed-deep.json) [four-key tiles](packed-sphere.json) | 13 | 8 | [5/6](packed.jsonl) |
| [Move value scale](rotated-deep.json) [before shuffle](rotated-sphere.json) | 13 | 8 | [5/6](rotated.jsonl) |

The [opt-in Metal kernel](../../experiments/trellis_attention.metal) stores 256 signed bytes plus a float holding a BF16-rounded scale per head. The allocated attention KV payload for eight layers at 512 positions drops from 32 MiB to 8.125 MiB by layout. This is only the cache. It excludes the weights, recurrent state and workspace. The [integrated worker](packed-worker.jsonl) reproduced all six packed token sequences. After transposing the query layout for comparison, the [guitar](verify-deep.json) and [sphere](verify-sphere.json) traces matched all 176,128 signed query codes and all 688 scales. [Invalid settings](guards.jsonl) returned errors without breaking the following valid request. The first remaining unequal attention value in both packed traces is token 1, channel 681. Check value accumulation and output rounding next. The ethics response still differed, so the packed path is opt-in. No timed win is claimed for it.

## First experiment, before the arithmetic changes

![Initial comparison, decompression, assembly and GPU counters](measures.png)

### Prompt processing

The earlier 1.62 s and 0.77 s came from the [previous repeat](../uzu/repeat.jsonl). The reference for this pass is the 0.7.5 release on the same [converted QTIP checkpoint](../uzu/README.md), MacBook Air M4, macOS 26.6.2. All three arms ran in the same session. Uzu and our engine shared the machine. Only one request ran at a time. No trace hooks were enabled.

The candidate splits the dot product into eight pieces, then reduces the partial sums. Four 8×8 Metal matrix accumulators share one weight tile for up to 32 prompt tokens. The previous path uses two accumulators for 16 tokens and writes the result directly. Both use the two-row Mojo decoder. In [calibration](tune.jsonl), the split candidate cut median time to first token by 15.3%, from 1.642 to 1.391 seconds. That includes two trials per prompt at 26, 34 and 108 tokens. The [choice](choice.json) was frozen before evaluation.

| Warm path | Median backend TTFT | Median HTTP time | Faster TTFT vs Uzu | Faster HTTP vs Uzu |
|---|---:|---:|---:|---:|
| Uzu 0.7.5 | 1.345 s | 7.410 s | — | — |
| Prior, 16 | 1.679 s | 6.335 s | 5/12 | 6/12 |
| Split, 32 | 2.923 s | 7.448 s | 4/12 | 5/12 |

**Reject the split default.** It beat our previous TTFT only 3/12 times and never twice on the same chat. All 12 pairs between our implementations produced identical text. Compared with Uzu, only four pairs per implementation matched exactly. On those four requests the prior path won zero complete timings and the split path won one. The pooled medians hide large variation.

![Both orders for all six chats](first.png)

These six OpenAssistant chats were held out from calibration and reused from round one. We rotated the three arms and reversed order for each prompt. The reference logged zero cached tokens. Greedy generation with thinking off produced 16 tokens per request. Each engine reported the same input lengths. Prompt IDs were checked between our two arms, and directly against Uzu for the guitar trace only. HTTP time includes the full loopback response. TTFT is Uzu's backend log value (10 ms resolution) or our native worker’s timer through the first argmax. Neither is streamed client latency.

For effect sizes, average both orders within each chat, then take the median of the six percentage savings. A paired bootstrap resamples whole chats 10,000 times. Split vs prior complete time gave −11.7% savings (95% interval −60.5% to +23.1%). Split vs Uzu gave +0.7% (−97.9% to +21.2%). This small, noisy sample cannot establish an overall advantage. Other workloads were active. Keep all trials including the slow ones.

## Mojo GPU decompression

[The kernel](../../experiments/qtip.mojo) now reuses one vector of 16 input activations across one, two or four compressed rows per SIMD group. It reconstructs signed levels by arithmetic, accumulating one dot per row. The [integer check](check.json) compared all GPU variants with SDOT on 1,380,352 output rows from 129 matrices and spot-checked 516 scalar dots. This verifies integer reconstruction separately from floating-point scaling.

| Decode path | Median ms per token |
|---|---:|
| Expanded signed weights, two rows | 309.5 |
| Arithmetic decompression, one row | 872.6 |
| Two rows | 743.8 |
| Four rows | 619.1 |

The four-row kernel reduced the packed path’s time by 29.1%. The expanded path still took half as long. Each measurement covers six tokens after the first, and each short greedy sequence matched the control. The diagnostic process kept both buffers resident. Their weight payloads alone are 4.205 GB expanded and 1.300 GB packed. This does not demonstrate lower peak memory for an entire packed engine.

## ARM SME for real prompt rows

[SMOPA assembly](../../experiments/trellis_sme.S) computes 16 output rows by 16 tokens per tile, using the M4's 512-bit streaming vector length. The [driver](../../experiments/trellis_sme.cpp) reads layer-zero weights and the 16 actual signed activation vectors captured for each projection. All 533,504 integer outputs matched the four-row ARM SDOT implementation in every trial.

| Projection | SDOT | SME | Ratio | One-time weight pack |
|---|---:|---:|---:|---:|
| Recurrent input | 14.26 ms | 2.14 ms | 6.66× | 10.02 ms |
| FFN gate/up | 26.92 ms | 8.04 ms | 3.35× | 16.10 ms |
| FFN down | 12.78 ms | 2.75 ms | 4.64× | 8.66 ms |

[Ten alternating pairs per shape](sme.jsonl), one CPU thread. SME won all 30. Its timing includes packing prompt activations and transposing the output. Both methods start with expanded weights. Weight packing happens once per matrix outside the repeated timing. This measures only the integer core and gives no direct speed ratio against Metal. The CPU experiment stays separate from the GPU worker.

## What the hardware reported

The [Xcode 26.6 replay](xcode.json) of the [FFN probe](../../experiments/trellis_probe.mm) used eight dispatches, 16 tokens, 18,432 rows, K = 2,560, real expanded layer-zero weights and fixed signed inputs. This was the original unsplit prefill kernel. The [capture hashes](replay.sha256) include the timed Metal library.

* Kernel occupancy was **80.38%**, with 35 registers and no spills. Device throughput was **43.54 GiB/s** (42.60 read, 0.94 write), with 361.45 MiB read and 8 MiB written in total.
* Instruction throughput limiter was 83.00%, FP32 limiter 79.60%, compute launch limiter 60.66% and last-level cache limiter 11.17%. These point toward instruction work on this dispatch. They cannot identify the dominant cost of the full engine. [Apple defines limiters](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-a-visual-timeline) as including useful execution and stalls. Do not interpret them as stalled-cycle percentages or add them.
* **Stalled GPU cycles remain unmeasured.** The [Metal API](metal-api.jsonl) exposed only timestamps. [Instruments](xctrace.log) rejected the selected GPU profile. The probe’s logical weight rate is an estimate, excluded from the hardware figures.
* [112 command buffers](steps.jsonl) across six [diagnostic requests](validated.jsonl) with corrected 16-token prefill showed a 2.61 ms median gap between GPU commands, 127.37 ms maximum. Those gaps totaled 3.02% of native request time. They include CPU work and queue delays. Single-token command buffers took 158.76 ms median GPU time and 161.70 ms median host wait after submission. The wait overlaps GPU execution.
* [System-wide graphics traffic](bandwidth.jsonl) used real AMC GFX DCS read and write byte deltas over elapsed nanoseconds. Three trials each gave 16.63 GB/s background, 12.95 GB/s prior prefill, 13.79 GB/s split prefill, 20.22 GB/s expanded chat and 11.44 GB/s packed chat. The background changed too much for reliable subtraction. The chat figures include prompt processing. None of these values is process-only bandwidth.
