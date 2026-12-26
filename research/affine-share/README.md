# Blazer v0.2 experiments · 64K attention on Apple M4

**Keep the current default.** Blazer's default flash worker used 57.8% less peak process memory than MLX-LM on the 64K document and took 12.0% longer to first token. The new adaptive path reduced memory slightly further but lost to the default on the full document. At 8K the compact worker beat the default in both orders. Stock MLX-LM started sooner in both.

[Reproduce](REPRODUCE.md) · [Verified inputs](document.jsonl) · [Statistics](stats.json) · [Rebuild graphs](report.mjs) · [Previous complete 64K run](../affine-flash/README.md)

## Complete 64K requests

**Blazer retained its memory advantage. MLX-LM started and finished sooner.** Both produced the same 32 tokens as the earlier run. That prefix identified the HTTP library but ended before the second name. This result checks prefix agreement only.

| Worker in launch order | First token | Prompt tok/s | Complete request | Decode tok/s | Peak process |
|---|---:|---:|---:|---:|---:|
| Blazer adaptive A | 2,481.66 s | 26.4 | 2,488.20 s | 4.74 | 5.45 GB |
| MLX-LM | 1,055.21 s | 62.1 | 1,063.21 s | 3.88 | 13.04 GB |
| Blazer adaptive B | 1,344.97 s | 48.7 | 1,350.42 s | 5.69 | 5.43 GB |
| Blazer default flash | 1,181.43 s | 55.5 | 1,186.64 s | 5.95 | 5.51 GB |

![Four complete 64K trials on the M4 in launch order](comparison.png)

[First pair](whole64.jsonl) · [System samples](whole64-load.log) · [First pair chart](whole64.png) · [Blazer repeat](repeat64.jsonl) · [Repeat load](repeat64-load.log). Adaptive A took 2.35 times as long to first token as MLX-LM. Adaptive B took 1.27 times as long. Peak process memory was 58.2% and 58.4% lower. All used the same 65,536 input token IDs. Only 31 tokens contribute to each decode rate. Blazer used adaptive MTP and accepted 13 of 16 predictions in both adaptive runs. Stock MLX-LM used ordinary generation.

The [earlier default](../affine-flash/README.md) took 861.48 s versus 743.28 s for MLX-LM. This study used a newer scratch allocation and a different background workload. The set of unrelated processes changed during the comparison. The two adaptive runs used the same binary, settings and input. The second reached its first token 18 minutes 57 seconds sooner. We therefore added a default control immediately afterward. MLX-LM ran once at 64K.

All 703 pressure samples were normal during the first pair. Cumulative system swapouts still rose by 89,740. GPU utilization includes other work on the shared Mac. It was at 82% in a spot check even after the first pair had exited.

![Adaptive B versus the default Blazer worker in 2048-token blocks](repeat.png)

In the repeat, adaptive B took 163.5 seconds longer to first token (13.8%) and 163.8 seconds longer overall (13.8%) than the default. It saved 78.4 MB of peak process footprint. All 502 pressure samples in that pair were normal and swapouts were unchanged. Every quarter took longer in the adaptive run. The first 32K already accounted for 60.1 s of the gap, before the change to 32 partitions. The fixed order and competing GPU activity prevent attributing the difference solely to the kernel.

![Time per 2048 tokens in adaptive Blazer](blocks.png)

Adaptive A spent 61.0% of its prefill time in the final 32K. Adaptive B spent 62.6% there. For B, matching the observed MLX-LM time through changes confined to the second half would require saving 290 s out of 842 s, or 34% of **all** work in that half. The next experiment should time projections and attention across the entire prompt on a quiet device. The [earlier 2K profile](../affine-recurrent/README.md) identified the Q4 feed-forward and recurrent projections as early bottlenecks.

## Complete 8K requests

![First token, full request and peak process footprint at 8192 tokens in both orders](orders.png)

All six requests produced the same 32 tokens, naming both libraries. Compact saved 0.7% and 5.1% to first token versus default Blazer, with 0.8% and 2.9% less total time. MLX-LM started and finished sooner in both orders. Compact took 14.1% and 7.2% longer to first token than MLX-LM, with 40.9% and 41.1% lower peak process footprint. The 8K score allocation only reaches 64 MiB in the default worker. The full measured footprint dropped by 22 MB and 33 MB versus the default.

[Pass A](whole8.jsonl) preceded the first 64K pair. [Pass B](reverse8.jsonl) followed it in reverse worker order. Each used the same hashed 8,192-token input. The timer starts after loading and a short warmup. It includes tokenization, prefill, draft priming where applicable and first-token selection. Total time includes generation. Peak process footprint comes from macOS `time -l` and includes loading and warmup. All [116 samples in A](whole8-load.log) and [54 in B](reverse8-load.log) showed normal pressure with no additional swapouts. All three workers ran more than twice as fast in B. This variation dwarfs the within-pass improvements.

## What changed in the worker

The default flash worker computes attention with a score matrix through 16,384 positions. Above that point it splits history into 32 independent sections, combines the partial sums and applies the output gate. The [new Mojo kernel](../../experiments/affine_flash.mojo) combines the last two operations in one dispatch. Each GPU thread rescales and normalizes eight channels in FP32, reads the matching gate and stores the gated BF16-rounded output. The KV cache, causal mask and history length are unchanged.

The [worker](../affine-flash/worker.patch) has two experimental settings. Both start streaming after position 4,096. Both leave single-token decode and two-token verification alone. The normal command line keeps the original policy.

| Flash worker | History partitions | Maximum shared scratch at 128 queries |
|---|---|---:|
| Default | 32 above 16K | 128 MiB |
| Compact | 8 above 4K | 32 MiB |
| Adaptive | 8 above 4K, 32 above 32K | 32 MiB through 32K, 65 MiB afterward |

Scores use four bytes per position per query and head. The streaming path needs 260 floats per partition, query and head. The allocation holds the larger of the two requirements. With 16 heads, 128 queries and 8 partitions, the partial sums need 16.25 MiB and the scores need at most 32 MiB. The buffer is shared across layers. Saving 96 MiB on this buffer does not mean saving 96 MiB per layer.

After [building](REPRODUCE.md), use a document that leaves room for the chat template and answer within 66,560 tokens.

```bash
./blazer mlx --mtp-flash --stdin 32 < document.txt
LAB_COMPACT=1 ./blazer mlx --mtp-flash --stdin 32 < document.txt
LAB_COMPACT=auto ./blazer mlx --mtp-flash --stdin 32 < document.txt
```

## Attention on a real document

The [extractor](document.py) verifies the [text and token IDs](../affine-long/sources.json) of a 65,536-token collection of technical manuals. It runs the embedding and the first three recurrent layers of the pinned 4-bit Qwen3.5-4B checkpoint in MLX-LM with continuous state and 512-token chunks. At layer four it records rotated BF16 queries and keys, values and the gate. All three recurrent states advance through the full document. This captures the first attention layer only.

The [Metal harness](screen.mm) transposes the same keys into Blazer's normal blocked layout. Both engines then compute causal attention and gating on the final 128 queries of each prefix. The wall clock covers submission through completion. Data capture, cache formatting, warmup, other layers and token selection are excluded. Stock MLX 0.32.4 uses `mx.fast.scaled_dot_product_attention` with BF16 inputs and a causal mask. These 128-query calls differ from MLX-LM's usual 2,048-token prefill steps.

![Comparison of attention times](attention.png)

| End of history | MLX | Blazer control | Compact | Second control | Adaptive |
|---:|---:|---:|---:|---:|---:|
| 8K | 102 ms | 98 ms | 70 ms | 97 ms | 57 ms |
| 16K | 124 ms | 215 ms | 207 ms | 206 ms | 144 ms |
| 32K | 169 ms | 343 ms | 327 ms | 291 ms | 291 ms |
| 48K | 299 ms | 539 ms | 533 ms | 511 ms | 516 ms |
| 64K | 465 ms | 549 ms | 609 ms | 690 ms | 767 ms |

The table pools 16 calls for [MLX A](mlx-a.jsonl) and [B](mlx-b.jsonl) and 12 per worker setting. The chart shows the first control pair. Compare each variant to the control directly to its left. The worker and its candidate were interleaved within each process. The separate MLX processes bracketed the packed-cache trials, earlier than the two worker comparisons. The 64K control itself moved from 549 to 690 ms. That spread makes precise cross-engine speed ratios unreliable.

![The two runs of each setting compared with the default](partitions.png)

The first control pair tested 8 partitions across the full document in [ascending](compact-a.jsonl) and [descending](compact-b.jsonl) order. The split changed after 32K in a follow-up, [descending](adaptive-a.jsonl) then [ascending](adaptive-b.jsonl). Compact lost 9.1% and 11.0% at 64K. Adaptive lost 15.7% and won 6.0%. Through 32K, the two settings execute the same code. At 8K and 16K it won three of four passes each. This was an exploratory choice on the same document. It needs independent validation.

## Other kernels tested

![Kernel experiments at 64K](experiments.png)

- [Shared tiles](../../experiments/affine_share.mojo) let four or eight SIMD groups share scores and split V channels across 32 queries. All three [variants](screen.jsonl) lost at 64K. These results do not isolate synchronization costs or register spills.
- [Contiguous loads](../../experiments/affine_stream.mojo) rearrange K and V in place into aligned groups of eight BF16 values. The entire 272,629,760-byte cache passed a bytewise round trip. The [synthetic test](packed.jsonl) favored the unrolled packed version by 2.7%. It gained 3.5% on [real inputs](mojo-a.jsonl) and lost 11.9% on the [repeat](mojo-b.jsonl). Pairing two query heads also failed to give a consistent win. Reordering time is outside the attention measurements. The probe retains both layouts to rotate kernels. The Blazer worker uses one.
- [Grouped matrix products](../../experiments/affine_group.mojo) flatten eight tokens and four query heads into a 32-row product. Each batch materializes 16 tokens of probabilities, then splits the value product across 8 or 32 segments. Both lost at 64K on [generated inputs](group.jsonl) and the [real prefix](group-doc.jsonl).

## Numerical and system checks

Both [compact](scalar.jsonl) and [adaptive](adaptive-scalar.jsonl) passed 20 scalar-reference cases, including the crossover, a 35-row partial batch ending at 66,560 and the final single-token position. Maximum relative L2 was 0.000284 against a limit of 0.005. All paired candidates were checked against the existing fused kernel before timing.

A [separate CPU calculation](reference.py) used float64 softmax, value multiplication and gating on eight rows per length across all 16 heads. At 64K, relative L2 was 0.162% for the [Blazer outputs](compact-check.jsonl) and 0.541% for MLX. The [packed](reference.jsonl), [grouped](group-check.jsonl) and [adaptive](adaptive-check.jsonl) comparisons give similar results. This is local numerical agreement with an unrounded reference. It cannot establish model quality, full-logit agreement or recurrent-state parity.

![Memory, timing and reference checks](memory.png)

The previous whole-model numbers come from [Blazer](../affine-flash/combined.jsonl) and [stock MLX-LM](../affine-flash/controls.jsonl) with identical input and 32 matching output tokens. The newer tests ran on the same 32 GB M4 MacBook Air in Low Power Mode. A single benchmark process ran at a time. Other applications and unrelated inference servers remained resident. Of 107 samples during the instrumented kernel tests, 87 showed elevated memory pressure, including one critical sample. The host added 1,410,163 swapouts within those intervals. The [minute without a benchmark](idle.log) also included critical pressure. The four columns in the kernel load logs are Unix time, macOS pressure level, GPU utilization percent and cumulative swapouts.
