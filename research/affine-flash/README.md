# Faster Qwen3.5-4B prompt processing on Apple M4

**On the 65,536-token document, the two Mojo changes saved 3 minutes 12 seconds to first token. Stock MLX-LM still answered 1 minute 58 seconds sooner.** Peak process footprint was 57.3% lower than stock. This is one run per configuration on a shared 32 GB M4 MacBook Air in Low Power Mode.

```bash
./qwen mlx --mtp-flash --stdin 32 < prompt.txt
```

The new flag opts into both changes with adaptive speculation. The existing `--mtp-adaptive` path stays available as the control. Both accept 66,560 total tokens including template and reply. [Setup and commands](REPRODUCE.md) · [Raw statistics](stats.json) · [Benchmark binaries](binaries.sha256) · [Model hashes](../affine-long/weights.sha256) · [Prompt hashes](../affine-long/sources.json)

![Time to first token and peak footprint for four 64K runs](document.png)

| M4 worker | First token | Prompt tok/s | Whole request | Decode tok/s | Peak GB |
|---|---:|---:|---:|---:|---:|
| [Previous Mojo](controls.jsonl) | 1,053.27 s | 62.2 | 1,058.00 s | 6.56 | 5.90 |
| [Fused attention](document.jsonl) | 973.85 s | 67.3 | 978.76 s | 6.31 | 5.56 |
| [Fused + shared Q4](combined.jsonl) | **861.48 s** | **76.1** | **866.16 s** | **6.62** | **5.57** |
| [Stock MLX-LM](controls.jsonl) | 743.28 s | 88.2 | 749.54 s | 4.95 | 13.04 |

All four used the same 4-bit weights, [real documentation](../affine-long/inputs.py) and token IDs. All generated the same 32 tokens. The reply cap cut the answer off after the HTTP library. This checks agreement on a short prefix. Retrieval of both names at 64K remains unverified. The decode rate covers 31 tokens after the first. It cannot establish sustained decode performance.

### What changed at 64K

Fusing attention saved 79.4 seconds to first token. About 76.6 seconds of that difference came after 32K. With shared Q4 projections enabled too, the first token arrived another 112.4 seconds sooner. The combined run took **18.2% less time to first token** and **18.1% less time for the full request** than the previous worker. Its prompt rate was 22.3% higher. The remaining first-token gap to stock was 15.9%. The suite did not run a shared-Q4-only 64K case, so the second difference measures its incremental effect on top of fusion.

![Times for the four quarters with and without fused attention](quarters.png)

The [first fused run](document-load.log) preceded the [two new controls](controls-load.log), then the [combined run](combined-load.log) went last. Each timed request started with a fresh cache after a short warmup. Only one benchmark worker was loaded at a time. Other programs including an unrelated llama-server were resident. The GPU samples cover the whole system. All 64K pressure samples were normal except eight during stock MLX-LM. Cumulative swapouts were unchanged across these long runs. Fixed order, background work and temperature remain confounders.

The [prior study](../affine-long/README.md) measured 906.68 seconds for the previous worker and 654.45 for stock. Against those times, the combined run saved only 5.0% versus our previous worker and took 31.6% longer than stock. The fused-only result even changes direction. The new controls are closer in time and match the workload, but a repeat in reverse order is needed before making general speed claims.

## What MLX did on this Mac

MLX-LM [defaults to 2,048-token steps](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/generate.py#L323) and [holds back one token](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/generate.py#L431-L454). On this M4, for 256-wide BF16 heads and a multi-row causal prompt, [MLX's dispatch](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/scaled_dot_product_attention.cpp#L1352-L1370) depends on both the query length and the history length.

I [exported the primitive graph](dispatch.py) from installed MLX 0.32.4 using Qwen's 16 query heads and four KV heads. The [shape probe](dispatch.jsonl) showed a fused attention primitive for 2,048 queries against 2,048 keys. The 2,048 × 4,096 and 2,048 × 65,536 cases both showed matmul, softmax, matmul. So did the 128-query cases. These are isolated graph observations. A 2,048-token request itself starts with at most 2,047 queries because the generator saves the last token.

MLX also [dispatches a tiled quantized matrix product](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/quantized.cpp#L1035-L1065). Its [4-bit kernel](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/quantized.h#L2041-L2090) stages both inputs in padded threadgroup memory. Our previous Mojo kernel shared activations and unpacked weights in each SIMD group. The [new kernel](../../experiments/affine_panel.mojo) shares the unpacked weights too. Four SIMD groups cooperate on 64 output channels × 32 queries. The inner dimension advances by 32, padded to a pitch of 40 BF16 values. Accumulation stays FP32. The worker keeps the existing kernels below 64 prompt rows and for decode.

![Two 2K passes per engine configuration](chunks.png)

On the [2K document](chunks.jsonl), moving our chunk limit from 128 to 512 saved 0.6% to first token. MLX remained fast even with the same 128-row limit. Sharing the Q4 weights at 128 rows saved **13.0%** to first token and **12.1%** for a full request against the original 128-row path in the same study. That gets our 2K first token within 0.31 seconds of MLX's default. Each number is a two-request mean. These tests isolate one size and do not establish how much of MLX's advantage at 64K comes from its other kernels.

### Checking the shorter prompts

| Input | Earlier Mojo | Shared Q4 | Stock MLX-LM | Shared Q4 full requests won vs earlier Mojo |
|---|---:|---:|---:|---:|
| 1,024 | 7.11 / 8.40 s | 6.53 / 7.96 s | 6.13 / 8.47 s | 1/2 |
| 2,048 | 14.32 / 15.45 s | 12.45 / 13.59 s | 12.15 / 14.00 s | 2/2 |
| 4,096 | 30.11 / 31.31 s | 28.83 / 30.48 s | 24.90 / 27.25 s | 2/2 |

Times are first token / full request with 32 generated tokens. The [1K and 4K checks](confirm.jsonl) used fresh processes in both orders, with one stock run per size. The middle row uses two passes per setting within one resident process per engine. All 12 chunk tests and 10 confirmation requests matched the stock token sequence for their length. Shorter full requests than stock at 1K and 2K are sensitive to the output cap and MTP.

The [initial 2K pilot](short.jsonl) disagreed. Shared Q4 took 28.06 and 32.81 seconds to first token versus 16.06 and 19.26 seconds. All four Mojo requests ended under elevated memory pressure. Unrelated work was using the GPU. The [pilot log](short-load.log) includes waiting time and two small kernel probes while the scheduler was paused. I edited the monitoring script while it was running, causing a shell error after all five workers exited. The report checked all five records for input IDs, timing, non-overlap and token equality. The updated monitor completed the subsequent runs normally. Pressure was normal at the endpoints of the 12 chunk tests and at all 43 [confirmation samples](confirm-load.log).

## Why fuse attention at long positions?

In an [early 64K diagnostic](flash.jsonl), multiplying attention probabilities by values plus the output gate took 283 ms. Computing scores took 62 ms and softmax took 36 ms. These were separate calls. The [new Mojo kernel](../../experiments/affine_flash.mojo) streams 32 keys at a time for eight queries. It tracks the maximum, normalizing sum and weighted values in FP32. The GPU splits history into 32 parts. A final kernel rescales the partial sums to a common maximum before division. The [Apple matrix instruction](../../experiments/affine_mma.mojo) reads BF16 keys and values directly while retaining FP32 queries, probabilities and accumulation.

The [worker](worker.patch) selects this path for prompt batches of at least eight queries extending beyond 16,384 tokens. The cutoff is a conservative choice between the 8K and 32K measurements. Up to that point the prior score matrix needs at most 128 MiB. The partial sums add 65 MiB. At 64K the previous score matrix alone occupied 512 MiB. Neither path shortens the history. One- and two-token decode still use the original split-KV kernel.

![Matched attention timings under two different loads](attention.png)

At 64K the two [rotating](mixed-attn.jsonl) [screens](cached.jsonl) saved 47.3% and 22.3% per attention call, respectively. At 2K the same kernel lost both times. Keeping an extra copy of the query in registers also lost at 64K. The intermediate [plain fusion](flash.jsonl), [split value product](split.jsonl), [strip counts](strips.jsonl), [repeat](bench.jsonl) and [projection](panel.jsonl) [screens](mixed-panel.jsonl) with a [repeat](repeat-panel.jsonl) are retained. Their absolute timings vary widely with activity on this shared computer.

The [CLI smoke test](cli.txt) generated both library names at 1K. The [boundary checks](edges.jsonl) covered empty input, overflows and recovery on a fresh prompt.

The [lightweight](reference.jsonl) and [full](check.jsonl) scalar-reference checks gave identical errors on 15 shapes. They include the crossover, a partial tile spanning position 65,536 and the final legal position. The largest relative L2 difference on the fused path was 0.000171, and 0.000293 across all attention paths. The tolerance was 0.005. All tested Q4 projections matched the earlier Mojo kernel byte for byte. The comparison establishes kernel agreement with our reference and greedy output agreement on these inputs. Full recurrent-state or logits parity with MLX remains untested here.
