# Qwen3.5-4B on M4 · Dispatch, memory and MTP

Keep ordinary Q4_K_M decoding as the default. The isolated Mojo kernel and the combined projection are experiments. All comparisons used the same 32 GB Apple M4 and native macOS processes. The stock reference is the [pinned, unmodified Unsloth llama.cpp revision](../../engine/models.json) `963971fd`. Our native server uses Mojo for graph construction and ggml for the Metal operations. The standalone Mojo GPU kernel ran separately.

## Held-out chat

**No consistent win over stock.** The existing native build finished first against stock in 7 of 12 pairs on [four new conversations](../../experiments/m4_holdout.json). The median paired reduction in total time was 1.9%. Paired decode throughput improved 6.4%, while the first text took 10.9% longer. We kept the default unchanged.

![Full request times for four held-out conversations](holdout.png)

| Q4_K_M on Metal | First text | Decode tok/s | Total | Paired time vs stock | Wins vs stock |
|---|---:|---:|---:|---:|---:|
| Stock llama.cpp | 1.07 s | 7.65 | 7.27 s | Reference | — |
| Current native build | 1.12 s | 8.55 | 6.78 s | −1.9% | 7/12 |
| Combined gate and up projection | 1.08 s | 7.52 | 7.47 s | +9.8% | 4/12 |

Each row shows the median of 12 warm requests, with a 48-token budget and no prompt reuse. Paired changes compare each request to the same prompt and round on stock before taking the median. The times varied substantially. For example, stock took 5.57, 5.75 and 16.29 seconds for the same kitchen-herbs prompt. All three runs count. Every answer prefix matched byte for byte across the three builds.

To change the default, the combined projection needed to beat **each** reference in at least 10 of 12 pairs, improve the median pair for all four prompts and preserve outputs and the numerical snapshots. It won 5/12 against the current build and took 4.7% longer in the median pair. It lost the median pair to stock on all four prompts. For everyday chat, use `./qwen run "How can I keep basil alive on a windowsill?"`.

## Does MAX have a consistent lead?

The [earlier 64-token test](../4b-conversation/REPORT.md) favored MAX at BF16. That ranking changed with a shorter 32-token budget and a new run order. The first native block reached 4.35 tokens/s, MAX reached 3.87 and a repeat of our native build reached 3.74. Stock reached 4.43. Our own rate changed by 14% without a code change. The earlier ranking cannot be attributed to an engine feature from those numbers.

![BF16 scheduling tests in run order](max.png)

**The clearest MAX result came from changing just its scheduler.** With overlap enabled, MAX finished 7/8 paired requests sooner and used 11.2% less time in the median pair. Switching the scheduler preserved all eight answer prefixes. In the initial order the reduction was 26.7% (4/4 wins). In reverse order it was 3.2% (3/4). The smaller second result is a reason to test overlap in our own server before predicting a benefit.

This is four prompts repeated in two orders. GPU workloads ran sequentially. Some CPU compilation of the project probes coincided with the first BF16 sequence, including the standard MAX block. There were no project builds during the reversed pair. One startup was interrupted before any requests and restarted. Other applications stayed open and [sampled system swap use](load.txt) ranged from about 10 to 20 GiB. Swap occupancy alone cannot explain the timing changes.

**What MAX does differently.** I checked the installed MAX 26.7.0 source, the [active pipeline logs](backends.txt) and the public source. The [overlap pipeline](https://github.com/modular/modular/blob/main/max/python/max/pipelines/lib/pipeline_variants/overlap_text_generation.py) can submit current work before finishing host processing of the previous batch. Its [MLP implementation](https://github.com/modular/modular/blob/main/max/python/max/nn/linear.py) combines compatible gate and up weights into one matrix multiply. The [Qwen recurrent layer](https://github.com/modular/modular/blob/main/max/python/max/pipelines/architectures/qwen3_5/layers/gated_deltanet.py) uses a causal convolution and a fused recurrence, with a separate verification path. The public links track upstream development. The recorded runs used the installed release. These source observations do not provide per-kernel attribution for the BF16 result.

MAX rejected Q4_K. The BF16 tests use the [same original checkpoint](../4b-conversation/source-sha256.txt), via safetensors for MAX and a local BF16 GGUF for both llama.cpp builds. Token IDs returned by MAX matched the input IDs rendered by stock. In the first block, MAX matched two of four stock answer prefixes and both llama.cpp builds matched all four. The 32- and 48-token caps measure short prefixes and cannot establish complete-answer quality.

## Combining the projections

The [file layout](ffn-layout.txt) puts all 32 pairs of Q4_K gate and up matrices in adjacent ranges. Each matrix has 9,216 rows and 2,560 columns. The [guarded bridge](../../experiments/m4_join.inc) checks dimensions, adjacency, a shared backend allocation, span, weight scales and adapters. On a single token, the [Mojo graph](../../experiments/m4_join.mojo) projects into 18,432 values once, applies SwiGLU, then projects down. The original paths still handle other shapes. All 32 layers used mapped Metal buffers. Combining the projections avoids a matrix-vector launch per layer but still reads the same 849,346,560 gate and up weight bytes across the model for one dense pass.

On the original four prompts, the combined graph won 5/12 against stock and 3/12 against our normal build. Median paired request time was **1.7% longer than stock**. The unchanged native build won 8/12 against stock with 0.8% less median paired time. All 36 prefixes matched within each prompt. Separate [numerical checks](parity.json) matched all 16 greedy tokens, full-vocabulary logits and 52,691,548-byte recurrent-state snapshots at the prompt and final positions. These checks cover one additional sequence. The combined graph logged layer selection during graph construction, which could add some overhead.

We also changed the Metal Q4_K single-token launch from two SIMD groups per workgroup to four and eight. Four groups won 6/12 requests against the native control, with 1.1% less time in the median pair. Eight won 4/12, taking 3.6% longer. Neither justified a default change.

## Dispatch and memory

![Time per GPU operation, synchronizing once or after eight calls](dispatch.png)

The [Mojo test](../../experiments/m4_dispatch.mojo) measures the time spent inside the submission loop and total time through synchronization. A one-thread marker took 150 µs of host submission and 1,422 µs end to end in the median single-call test. At eight calls per wait those medians were 50 and 285 µs per call. These figures include runtime, queue and contention effects. They do not measure intrinsic GPU instruction latency.

* Queuing eight independent launches reduced the original Mojo operation's median paired time per call by **41.5%**. The equivalent stock reduction was **42.0%**. Both improved in all six launches. Successive generated tokens depend on the previous sample, so this cannot be applied as eight independent decode steps.
* A 64 MiB copy counted 64 MiB of reads and 64 MiB of writes. Effective throughput went from 25.2 to 41.7 GB/s. The six queued run medians ranged from 17.1 to 69.2 GB/s. The copy test measures effective bandwidth under load. It cannot establish the hardware limit. The test checked all copied words.
* The revised layout groups eight headers and 256 bytes of quantized data together for contiguous lane reads. It retains every packed value. Extra preparation took a median 4.38 ms for one layer. Compared with the original Mojo kernel it took 8.7% less paired time for one call and 2.9% less with eight queued, winning 4/6 launches in each test. Against stock it took **25.3% longer** for single calls and **40.6% longer** queued.
* The [kernel statistics](gpu/summary.json) cover 9,216 outputs of one captured layer. Maximum absolute error was 8.94 × 10⁻⁸ and relative L2 error was 2.65 × 10⁻⁷ against the stock capture. Both Mojo layouts agreed exactly. The original and striped layouts read 29,491,200 logical weight bytes versus 26,542,080 in stock Q4_K. Packing expands the weights by 11.1%. Actual off-chip traffic was not instrumented.

Displayed times and bandwidth are medians of the per-launch medians. Percentages use within-set ratios before aggregating. With this much load variation, the ratio of two printed medians can differ materially from the paired result.

## What makes MTP expensive?

![Time spent in target verification and drafting](mtp.png)

All three arms saw 12 requests with a 32-token cap. Each MTP arm accepted 153 of 213 proposals (71.8%) and matched all 12 ordinary answers. The main model ran 219 times after prefill instead of 372. A typical two-token verification took 186.6 ms, compared with 116.6 ms for a normal single-token target step. Drafting used another 18.7 ms per emitted token. That outweighed the target work saved.

| Configuration | Client tok/s | Median request | Paired time vs ordinary | Wins |
|---|---:|---:|---:|---:|
| Ordinary native | 8.55 | 4.60 s | Reference | — |
| One-token MTP, Q4 head | 7.75 | 5.08 s | +10.6% | 2/12 |
| MTP with two-row Metal kernel | 7.99 | 4.63 s | +6.4% | 4/12 |

For the default MTP arm, target work accounted for 84.6% of measured server decode time, drafting 14.6%, and the final accept-and-trim calls 0.005%. The median exposed trim call on a rejected step took 16.5 µs. This timing covers synchronous calls. Deferred device work may be charged to the next synchronization. The data give little reason to optimize that host call first.

The pinned Metal dispatcher in `ggml-metal-ops.cpp` normally selects its small-batch K-quant kernel from four rows. The [experimental build](../../experiments/build_m4_probes.mjs) allowed the existing kernel to process two or three aligned Q4_K and Q6_K rows. This reduced median verification time to 181.1 ms. It beat ordinary MTP by 6.0% in the median pair, winning 7/12. It still lost to ordinary decoding.

**How far from break-even?** The two-row version used 124.24 ms per generated token against 117.69 ms for ordinary decode. Over 372 tokens and 219 steps, the gap is about **11.1 ms per step**. At the same measured total cost, those steps would need to return 174 accepted drafts out of 213 (81.7%) to break even. The observed count was 153. This is a fixed-cost estimate. Changing the acceptance pattern can also change the cost of a step.

## Can Mojo reuse weights during verification?

![Matched GPU timings for two adjacent token positions](verify.png)

The [two-token Mojo kernel](../../experiments/m4_verify.mojo) reads original 144-byte Q4_K blocks directly. I replayed the first two generated tokens from the database-index conversation together. Stock Metal reproduced both greedy choices and the isolated stock graph reproduced all 18,432 captured activations exactly. The largest absolute difference for any Mojo version was 4.77 × 10⁻⁷ and the largest relative L2 error per position was 2.67 × 10⁻⁷. These are two real consecutive positions, representing the shape of one successful speculative step. This isolated test excludes drafting, recurrence and rollback.

| Gate, up and SwiGLU for both positions | Single call | Paired time vs stock | Eight queued, per call | Paired time vs stock |
|---|---:|---:|---:|---:|
| Stock Metal | 1,384 µs | Reference | 1,011 µs | Reference |
| Mojo, separate work for each position | 2,236 µs | +60.2% | 1,819 µs | +85.4% |
| Mojo, reuse packed bytes | 1,470 µs | +8.4% | 1,075 µs | +3.6% |
| Mojo, reuse decoded weights | 1,449 µs | +6.7% | 1,043 µs | +5.7% |
| Mojo, delay the sum until the end | 1,536 µs | +14.5% | 1,170 µs | +18.5% |

Each Mojo version launches once for both tokens. The first assigns separate SIMD groups to them. The others assign one group to both positions of an output row. This lets the group load one copy of each weight block and reuse it. Sharing decoded weights cut paired time by **33.7%** for a single call and **43.8%** when queued versus separate Mojo work, winning 6/6 runs in both cases. The gain over sharing packed bytes alone was only 0.2% in single calls, with 3/6 wins. The variation that delayed summation lost time. No Mojo version beat stock on the median single-call pair in any of the six runs.

The [initial comparison](verify-pilot/summary.json) and [first decode optimization](verify-intermediate/summary.json) are saved separately. The table and graph use the [final six runs](verify/summary.json) with all versions interleaved. Compare within each run. The independent single-token study above ran under different load.

**Next test.** On a greedy single-slot request, measure the gap between finishing the target pass and starting the next one. Try keeping the sampled token on the GPU and overlapping host output work with the next forward pass, as MAX does. Check cancellation, stop tokens and exact answers before accepting any speed result. The current evidence favors investigating that gap over installing the slower standalone kernel.

[Reproduction steps](REPRODUCE.md) · [Client records](requests.jsonl) · [Paired measurements](summary.json) · [Per-step timings](stages-us.json) · [Source and binary hashes](sha256.txt)
