# What happens when our engine runs MLX weights?

**The 2-bit checkpoint accelerates decode in both engines. The experiment gives no convincing evidence of a general MLX kernel advantage.** Our prototype got close to MLX-LM during generation, then lost every complete 2-bit request. Most of the difference was in prompt processing. Keep Mirai as the default. This particular MLX 2-bit conversion failed all 12 short checks in both engines.

[Reproduction](REPRODUCE.md) · [Paired statistics](stats.json) · [Full requests](chats.jsonl) · [First kernel runs](kernels.jsonl) · [Repeated runs](repeats.jsonl) · [Checksums](sha256.txt)

## Same file in each engine

The [new loader](../../experiments/affine.h) reads packed words, BF16 scales and biases directly from the two local MLX checkpoints. It maps gated attention and recurrent projections to our existing Qwen layout and reuses the tied embedding for the vocabulary projection. The [Mojo kernel](../../experiments/affine.mojo) runs all large projections. The [adapter](adapter.patch) creates a separate build of the native worker, preserving the [Mojo block graph](../../engine/graph.mojo), recurrent path and attention implementation. It uses floating-point KV storage and the existing graph’s rounding choices. MLX-LM runs its own model code. This is a comparison of two whole implementations, including their precision and scheduling choices.

The [runner](run.mjs) reused the ten human questions assigned to the 128-token group in the [earlier benchmark](../uzu-early/sources.json), now capped at 64 tokens. Inputs spanned 20–61 tokens. All 50 warm requests produced 64 tokens. Input IDs matched across all workers. The 32 GiB M4 stayed in Low Power Mode at all 25 launches. Each of the five configurations ran once per position, with two timed requests in each block after a warm-up. A worker exited before the next started. These clocks run inside the worker, from tokenization to completion, without HTTP or loading. Decode is 63 divided by the seconds after token one. These results are separate from the [v0.01](../v0.01/README.md) longer HTTP trial.

| Runtime and weights | Decode tok/s | First token | Complete reply | Literal checks |
|---|---:|---:|---:|---:|
| MLX-LM · 2-bit | 18.00 | 428 ms | 3.86 s | 0/12 |
| Our Mojo · 2-bit | 17.69 | 881 ms | 4.45 s | 0/12 |
| MLX-LM · 4-bit | 13.86 | 464 ms | 5.03 s | 12/12 |
| Our Mojo · 4-bit | 12.24 | 815 ms | 5.99 s | 12/12 |
| Our default · Mirai | 14.56 | 316 ms | 4.67 s | 11/12 |

![Worker comparison on 64-token replies](chats.png)

The table gives separate medians. For a fair head-to-head comparison, compute the difference on each question first. Percent time saved is 100 × (1 − test / control), and decode improvement is 100 × (test / control − 1).

| Test vs control | Paired decode improvement | Paired time saved | Test finished sooner |
|---|---:|---:|---:|
| MLX 2-bit vs MLX 4-bit | +32.90% | +23.74% | 10/10 |
| Mojo 2-bit vs Mojo 4-bit | +29.65% | +17.95% | 10/10 |
| Mojo 2-bit vs MLX 2-bit | −1.17% | −13.39% | 0/10 |
| Mojo 4-bit vs MLX 4-bit | −5.56% | −14.95% | 1/10 |
| Mojo 2-bit vs our Mirai | +13.60% | −4.02% | 4/10 |

Mojo 2-bit beat our Mirai decode on all ten prompts, but took longer to start on all ten. The two individual median durations suggest a different winner because the middle observations come from different questions. Against MLX-LM with the same 2-bit weights, Mojo won five decode comparisons and lost five. The exploratory 95% question bootstrap interval for the median rate difference spans −13.12% to +6.01%. With ten prompts across five launch blocks, small effects are uncertain.

![Where the worker time difference accumulated](gap.png)

The prototype batches prompt positions on the second grid axis, with each position doing its own matrix–vector multiply. It has no affine matrix tile that reuses weights across tokens. The total gap against MLX-LM on the 2-bit file was 6.62 s. The first-token part accounted for 5.93 s. That clock includes tokenization and setup. A tiled prompt kernel is the next experiment, with the usable 4-bit file as a control.

## What makes the format different?

For a group of 64 weights, the 2-bit file uses 16 bytes for the codes and four for the scale and bias. The 4-bit file uses 32 plus four. That cuts stored projection data by **44.4%** at 2 bits. The [MLX Metal implementation](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/quantized.h) and [dispatch code](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/quantized.cpp) show how the fast path reuses activations across rows. For an affine group the dot product can be computed as `scale × dot(codes, x) + bias × sum(x)`. The implementation can mask codes in place and compensate for their bit positions once on the activations. Our implementation uses the same idea.

The [payload count](payload.txt) sums compressed projection tensors and their metadata, counting the tied output head once. It excludes the separate input embedding and non-projection tensors. These numbers are static storage, not measured DRAM traffic.

| Weight representation | FFN | Vocabulary | Other projections | Total |
|---|---:|---:|---:|---:|
| MLX 2-bit · group 64 | 708 MB | 199 MB | 408 MB | 1.314 GB |
| MLX 4-bit · group 64 | 1,274 MB | 358 MB | 734 MB | 2.365 GB |
| Mirai 4B-S · QTIP | 672 MB | 240 MB | 396 MB | 1.308 GB |

The 2-bit affine and Mirai payloads are almost the same size. [Mirai](https://huggingface.co/trymirai/Qwen3.5-4B-S/blob/e7cb93ffb051446c1e5d540ba44dc77adb7537a6/README.md) uses mixed trellis codes and rotations. Our [packed Mirai implementation](../../experiments/qtip.mojo) rotates and quantizes activations, reconstructs overlapping code windows and derives the weight values. That extra work is a plausible reason for its slower decode. This test does not isolate the exact cost of those steps, GPU bandwidth or occupancy.

## Direct operation tests

For each precision we compared [MLX quantized_matmul](probe.py) with [our Mojo projection](probe.mm) on the same matrix rows and exactly representable input vector. Gate and down concatenate the 32 layer matrices into one large matrix each. The vocabulary test uses the real 248,320-row head. This deliberately reduces the impact of weight caching and dispatch counts. It differs from 32 sequential layer calls.

![Repeated matched matrix tests](kernels.png)

Each measurement includes dispatch and a host wait. MLX uses its Python API and the Mojo kernel uses the native Metal driver. Six separate launches per configuration each warm up three times and record 15 calls per shape, for 1,080 samples. The plotted statistic is the median of the six individual launch medians. On 2-bit gate, down and vocabulary, MLX won 3/6, 4/6 and 3/6 paired launches respectively. On the 4-bit vocabulary test Mojo won 6/6. The [raw launch medians](stats.json) vary substantially. These data cannot establish a universal kernel ranking.

## Numerical limits

* The probe vector matched exactly across 625,152 outputs per precision, 1,250,304 in total. This is one deterministic activation pattern, with all rows checked in the first test series.
* [2-bit logits](verify2.jsonl) had a median first-step cosine similarity of 0.998314 versus MLX-LM. The first greedy token matched on 9/10 chats, the entire 64-token continuation on 4/10. At [4 bits](verify4.jsonl) the corresponding figures were 0.999860, 10/10 and 6/10. Whole-model numerical parity remains open.
* [Our 2-bit answers](test2.jsonl) missed all 12 [v0.01 checks](../v0.01/answers.json). [Our 4-bit answers](test4.jsonl) matched all 12 exactly. These probes do not establish overall quality or the quality of another 2-bit method.
* During bring-up, high token IDs overflowed the byte-offset arithmetic for the 4-bit embedding. The fixed loader widens before multiplication. The [repeat trace](fixed.log) on a 28-token arithmetic question matched all input embeddings and the first normalization. The next recorded convolution output differed slightly. All reported performance runs use the fixed build. The exact origin of the remaining numerical drift has not been isolated.
