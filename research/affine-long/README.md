# Qwen3.5-4B reads 65,536 input tokens on an M4

**The new worker read 65,536 tokens and generated a 32-token reply using 54.8% less peak process memory than stock MLX-LM. Stock reached the first token 252 seconds sooner.** Both produced the same 32 output tokens. This was one sequence on a shared 32 GB M4 MacBook Air in Low Power Mode.

| 65,536 input tokens | Mojo + Metal | Stock MLX-LM repeat |
|---|---:|---:|
| Time to first token | 906.68 s | 654.45 s |
| Total request time | 910.37 s | 659.53 s |
| Peak process footprint | 5.90 GB | 13.05 GB |

```bash
./qwen mlx --mtp-adaptive --stdin 32 < prompt.txt
```

Input, chat template and reserved output share 66,560 tokens. Plain text goes on stdin, including the question. The CLI prints the completed answer. The new capacity applies to the experimental MLX adaptive path. The ordinary tiled, fused and original MTP workers keep their previous limits.

[Build and reproduce](REPRODUCE.md) · [Initial sweep and output IDs](sweep.jsonl) · [Statistics](stats.json) · [Prompt hashes](sources.json) · [Weight hashes](weights.sha256) · [Binary hashes](binaries.sha256)

## Waiting for a reply

![Time to first token and time saved across the nine document lengths](latency.png)

One worker at a time read successively longer excerpts from real llama.cpp manuals. Each request used a fresh cache and asked the same question about the server introduction. Both tokenizers produced identical input IDs at all nine lengths. A short excluded warmup preceded each timed request. All replies hit the 32-token cap. K denotes 1,024 input tokens.

| Input | First token, Mojo / MLX | Input tok/s, Mojo / MLX | Decode tok/s, Mojo / MLX | Peak GB, Mojo / MLX |
|---:|---:|---:|---:|---:|
| 128 | 0.64 / 1.33 s | 201.1 / 96.3 | 28.63 / 16.24 | 3.01 / 3.31 |
| 512 | 3.70 / 2.76 s | 138.5 / 185.6 | 22.40 / 19.08 | 3.01 / 3.82 |
| 1K | 6.67 / 6.75 s | 153.5 / 151.8 | 27.57 / 19.11 | 3.01 / 4.17 |
| 2K | 14.09 / 12.02 s | 145.4 / 170.3 | 26.77 / 16.38 | 3.02 / 4.80 |
| 4K | 28.48 / 24.86 s | 143.8 / 164.8 | 21.87 / 15.39 | 3.12 / 5.04 |
| 8K | 62.23 / 55.56 s | 131.7 / 147.5 | 18.37 / 13.91 | 3.30 / 5.56 |
| 16K | 129.23 / 111.44 s | 126.8 / 147.0 | 14.22 / 14.48 | 3.67 / 6.67 |
| 32K | 308.96 / 259.40 s | 106.1 / 126.3 | 12.88 / 10.69 | 4.42 / 8.89 |
| 64K | 906.68 / 654.45 s | 72.3 / 100.1 | 8.40 / 6.10 | 5.90 / 13.05 |

### Why the first pass was misleading

The [initial stock run](sweep.jsonl) took 653.47 seconds at 32K and 1,094.72 seconds at 64K. We saw elevated memory pressure during both. A CPU-heavy Rust build ran during the 32K test. The Mac also had unrelated llama-server processes resident. The benchmark loaded just one of our comparison workers at a time, and all recorded process intervals were disjoint. Stock ran first across the sweep, followed by Mojo.

We reran [32K on stock](repeat.jsonl) and then [every other stock length](stock.jsonl), recording [load and pressure](repeat-load.log) at [ten-second intervals](stock-load.log). The complete second pass is the stock column above. The first pass remains in the latency figure. Relative to that initial pass Mojo appeared to save 52.7% at 32K and 17.2% at 64K. Against the repeat Mojo waited **19.1% longer** and **38.5% longer**, respectively. Neither comparison isolates the cost of competing processes. Only stock was repeated at the two longest lengths.

Mojo reached the first token and finished the reply sooner at two of nine lengths, 128 and 1K. Its peak process footprint was lower at all nine. Input rate includes tokenization, prompt processing and first-token selection. Mojo generated faster at eight lengths, but the generation column covers only 31 tokens after the first. Each plotted timing represents one observation. Launch order, thermal conditions and background work limit speed claims.

The first token matched on all nine inputs and all 32 output IDs matched on eight. The two stock passes produced identical replies at every length. Both engines named the two libraries through 16K. At 32K and 64K the cap cut both replies off after they named the HTTP library. Retrieval of both names at those lengths remains unverified.

### Did the new code improve our worker?

The [2K controls](repeat.jsonl) used the same 2,048-token input and 32-token reply in both orders. The control lifts the allocation limit while keeping the previous kernels and 64-row chunks. Both comparisons gave identical replies. This small test measures the combined changes.

| Order | Control TTFT | New TTFT | Time saved to first token | Full request time saved |
|---|---:|---:|---:|---:|
| Control first | 17.79 s | 15.11 s | 15.1% | 12.0% |
| New first | 17.34 s | 14.16 s | 18.3% | 17.1% |

![Input rate, peak memory and short reply speed](scaling.png)

## What changed

- The [worker](worker.patch) grows attention history with the request. Each of eight target layers and the draft layer needs 4,096 bytes per position. Keys and values already rounded to BF16 now occupy two bytes each. A 32-position block stores transposed keys and row-major values. Recurrent state stays FP32.
- [Mojo GPU](../../experiments/affine_long.mojo) uses 32 × 32 SIMD-group products for query-key scores, probability-value products and the draft head's two prompt projections. Up to 128 input positions share one chunk. A single FP32 score buffer is reused across target layers. At 65,536 positions it occupies 512 MiB. The [four-row scan](../../experiments/trellis_scan.mojo) keeps the recurrent state in registers through each chunk.
- [Metal](../../experiments/affine_long.metal) packs the rotated history, masks future positions, applies softmax and gates the result. For one or two token verification, groups of lanes read adjacent keys and exchange their weights for the value reduction. The target still verifies against the full vocabulary.
- The [paired projection check](check.jsonl) measured 5.28× and 5.77× median speedups for the two draft projections over per-token matrix-vector calls. A wider 4-bit target kernel was slower on all three tested shapes in both the [screen](screen.jsonl) and repeat. The worker retains the earlier target projection tiles.

The [attention test](check.mm) compared ten shapes, including partial tiles, a 35-query batch crossing position 65,536 and one query at the last legal position. The largest relative L2 difference versus the original scalar kernel was 0.000172. The Q4 candidate matched all tested output elements exactly. The two BF16 draft matrices had relative L2 errors below 0.000044. The [request tests](edges.jsonl) checked a 1,024-token prompt plus output, over-limit and empty inputs, and a clean next request. These comparisons do not establish full model numerical parity with MLX.

## Where time goes next

![Effective input throughput throughout one 65,536 token request](chunks.png)

The first 2,048 tokens took 13.9 seconds and the final 2,048 took 46.3 seconds. The second half of the same request took 598.0 seconds versus 308.7 for the first half. This is consistent with full attention reading an increasing amount of history. It does not isolate kernel cost. The next experiment should measure scores, softmax and values separately at fixed positions, then try fusing those stages to avoid writing and rereading the full score tile.
