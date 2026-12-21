# Qwen3.5-4B on Apple M4 · GPU sampling and scheduling

**Keep ordinary Q4_K_M decoding as the default.** The final asynchronous path won 6/12 requests against stock llama.cpp at 32 tokens and 6/12 at 64. The respective median paired time savings were 0.09% and 0.51%. The next forward pass was submitted while the first token's copy was still pending in all 552 measured pairs. Removing that host wait had little effect on whole requests.

| Output cap | Server | First text | Decode tok/s | Total | Paired time vs stock | Wins vs stock |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Stock llama.cpp | 604 ms | 10.83 | 3.53 s | Reference | — |
| 32 | Existing native | 605 ms | 11.28 | 3.59 s | −2.58% | 7/12 |
| 32 | Asynchronous | 695 ms | 10.90 | 3.43 s | −0.09% | 6/12 |
| 64 | Stock llama.cpp | 713 ms | 10.37 | 6.83 s | Reference | — |
| 64 | Existing native | 625 ms | 10.15 | 6.89 s | +4.04% | 3/12 |
| 64 | Asynchronous | 641 ms | 10.56 | 6.55 s | −0.51% | 6/12 |

The table shows medians per server and median **paired** changes within the same prompt and round. At 64 tokens the individual time changes against stock ranged from −9.4% to +23.2%. Paired decode rate rose 0.72% and first text took 1.91% less time. Against our existing native build, asynchronous decoding won 7/12 with 1.62% less paired time. At 32 tokens it won 5/12 against native. The two caps used different conversation sets, so these runs cannot isolate the effect of answer length.

All **252 timed requests** across seven experiments returned byte-identical text within each comparison. This includes 84 stock and 168 comparison responses. The tests cover short greedy prefixes. The findings do not establish model accuracy or performance on other Macs. The [previous MAX test](../m4-study/REPORT.md) used BF16. No direct MAX speed comparison is implied by this Q4_K_M study.

![Paired times and wins for each request experiment](requests.png)

## What changed

The [pinned llama.cpp build](../../engine/models.json) already has Metal argmax kernels. Its automatic greedy sampler allows CUDA, ROCm and MUSA. The original Metal reduction can return a larger token ID on a tie, whereas the common greedy sampler chooses the smallest. The [experimental build](../../experiments/build_pipeline.mjs) fixes that rule at both levels of the reduction and enables Metal for eligible greedy chains. The [15 device checks](ties.txt) include a 248,320-element vocabulary, ties spanning partitions, a short row, zeroes, negative infinity and a maximum at the last element. The columns are vocabulary width, case, reference ID and actual ID.

For a sampled row the backend returns one 32-bit ID instead of a full 248,320-element float32 logits vector. That reduces the logical readback from 993,280 to 4 bytes per row. The model still computes every logit. Apple unified memory means those byte counts do not describe PCIe traffic or establish a bandwidth ceiling.

The scheduling experiment follows two ideas from other engines. [MAX keeps generated IDs on the device](https://github.com/modular/modular/blob/main/max/python/max/pipelines/lib/pipeline_variants/overlap_text_generation.py) to populate future inputs. [MLX LM starts its next step before yielding the current token](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py). The implementation here processes pairs. On the first step a [Metal buffer](../../experiments/pipeline_metal.inc) holds the selected ID independently of the ordinary reusable output array. A queue-ordered blit feeds the next token embedding. The [server](../../experiments/pipeline_decode.inc) submits that step before reading the first ID on the CPU. Tokenization, streaming and stop decisions stay on the host.

This is a native experimental server using Mojo decoder graphs and a modified ggml Metal backend. The separate Mojo verification kernel does not run inside these server timings.

The [11 session checks](checks.json) cover one-, two- and seven-token limits, a stop on the first token of a pair, fresh requests after stopping and canceling, logit bias and temperature fallbacks, different histories and the chat endpoint. The [server trace](session.txt) shows that a disconnect canceled task 44. The server finished another already-submitted pair before releasing that slot. A new request then matched stock. This prototype targets one greedy text stream at a time. The CPU still receives the IDs for output and can discard an extra computed position on early stop.

## Why the first attempt waited

The first feedback build checked the GPU too early, when it bound the token input. On the next build, I moved the measurement to **after** submitting the second forward pass and before reading the first ID. The first token's copy had already completed in 180 of 180 timed pairs. Recording that Metal owns a copy of the CPU inputs still gave zero early submissions on four new chats.

A [scheduler trace](trace.txt) showed two synchronization calls in the input-copy path for an empty recurrent-state view. The experimental scheduler skips this one copy only when the source and destination are both empty, the source is a CPU view named `rs_s_copy (view)` and the destination is the experimental MTL0 path. Nonempty state copies keep their ordering. On the same four prompts, the server then submitted the next step with the first ID pending in **180 of 180 pairs**. This measures scheduling overlap. Successive tokens still depend on each other.

| Development test | Output cap | Paired time vs stock | Wins vs stock | Other comparison |
|---|---:|---:|---:|---|
| GPU greedy sampling | 24 | −3.69% | 9/12 | −1.67% vs native, 6/12 |
| Feedback before fixing the wait | 24 | −1.85% | 8/12 | −3.94% vs GPU sampling, 7/12 |
| Feedback on second prompt set | 32 | +2.39% | 5/12 | −4.50% vs native, 8/12 |
| Host input lifetime fix alone | 32 | −2.04% | 7/12 | −8.18% vs native, 10/12 |
| Both scheduler fixes | 32 | −0.09% | 6/12 | +0.34% vs native, 5/12 |

The last two rows use the same [four everyday conversations](../../experiments/pipeline_prompts.json), with fresh controls in each block. The unchanged native build moved from +4.74% to −2.58% against stock between those blocks. A change of that size in the controls makes a small difference between blocks unreliable. In the last row, paired time against stock ranged from 10.96% less for the explanation of floating clouds to 5.16% more for the overnight guest. The following bars summarize each arm separately.

![Time to first text and total time on four conversations](chats.png)

## MTP

Both MTP configurations used a one-token Q4_K_M head. They accepted 108 of 159 proposals (67.9%) and reproduced the same stock text on all 12 requests. The experimental path combines GPU greedy sampling with the existing small-batch Metal kernel for aligned two-row Q4_K and Q6_K verification. The server logs confirm both paths. Pairing two ordinary decode steps is disabled for MTP.

| Configuration | First text | Decode tok/s | Total | Paired time vs stock | Wins |
|---|---:|---:|---:|---:|---:|
| Stock llama.cpp | 695 ms | 10.96 | 2.74 s | Reference | — |
| MTP with stock verification | 691 ms | 10.85 | 2.84 s | −0.05% | 6/12 |
| MTP with GPU sampling and two-row verification | 653 ms | 10.21 | 2.96 s | +4.36% | 5/12 |

Against standard MTP, the revised path used 0.77% less paired time and won 6/12. This comparison cannot isolate which of the two changes contributed to any individual difference. The GPU feedback path and MTP share the same target model. Neither accelerates every workload. [Other Metal users have reported similar MTP regressions on different hardware](https://github.com/ggml-org/llama.cpp/issues/23752).

## Mojo verification kernel

[MLX's quantized Metal code](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h) computes multiple outputs per SIMD group. I tested two adjacent rows per group in [Mojo](../../experiments/m4_verify.mojo), keeping Q4_K's original layout. A second change masks the high four bits of a byte and divides the corresponding scale by 16 to replace a shift. The earlier Mojo code already reused each decoded weight across both verification tokens.

The [captured tensors](tile/tensors.sha256) match the [previous study](../m4-study/verify/tensors.sha256) by SHA-256. The test runs two 2,560-wide input vectors through one layer's gate and up projections and SwiGLU, producing 18,432 values. Stock exactly reproduced the saved graph output. A pilot applied the Q4_K scale twice and failed the error check before timing, with 0.473 maximum absolute error. I corrected the branch and restarted. In the [six measured processes](tile/summary.json), maximum absolute error was 4.77 × 10⁻⁷ and maximum relative L2 error was 2.51 × 10⁻⁷.

| Both changes together | Stock per operation | Mojo per operation | Paired time vs stock | Wins vs stock | Paired time vs earlier Mojo |
|---|---:|---:|---:|---:|---:|
| Wait after every operation | 1,427 µs | 1,446 µs | +0.72% | 3/6 | −3.41% |
| Wait after eight operations | 1,052 µs | 1,001 µs | −5.36% | 5/6 | −9.78% |
| Repeat, wait after every operation | 1,451 µs | 1,487 µs | +0.30% | 3/6 | −4.64% |
| Repeat, wait after eight operations | 1,151 µs | 1,124 µs | −4.44% | 5/6 | −10.78% |

After the 64-token server block, I ran the same binary in [six fresh processes](repeat/summary.json) with the same inputs. Against earlier Mojo, the combined changes won 12/12 processes with eight calls per wait and 11/12 with one call. Against stock Metal, the corresponding counts were 10/12 and 6/12. The maximum errors were unchanged.

These are repeated operations on the same tensors, with no drafting, other layers or token selection. Eight queued calls measure throughput when the host can submit several independent operations. A real MTP verifier has dependencies between layers. The server's MTP rows above use the existing ggml Metal operation. The next test should place the Mojo kernel between the surrounding operations on the same command stream and measure the entire verification pass, including any cost of moving data between runtimes.

![Paired Mojo kernel timings compared with stock Metal](kernel.png)

## Method

* Tests ran as local processes on one 32 GB M4 MacBook Air. The reference is the unchanged Unsloth llama.cpp revision `963971fd`. The current native build supplies our second reference. All three servers in a comparison kept the same pinned Q4_K_M GGUF resident. One request ran at a time.
* Each warm server ran four conversations three times in rotating order, placing each server first, second and third once per prompt. An eight-token warm-up per server is excluded. The client used identical rendered prompts, temperature zero, thinking disabled, one slot, 4,096 context, full Metal offload, disabled prompt caching and a 24-, 32- or 64-token output cap. The feedback path also places token embeddings on Metal.
* The client timed each stream from submission to completion and measured first text at the first nonempty chunk. Reported decode rate divides output tokens after the first by the remaining elapsed seconds. Chunks can contain several tokens. These are short answer prefixes. The comparisons check byte equality, token counts and no cache hits. They do not establish logit or recurrent-state parity for every request.
* Per-arm table entries use medians. Paired percentages take the median of the individual ratios for the same prompt and round before subtracting one. They can differ from dividing two displayed medians. A win requires less total elapsed time. A candidate requires at least 10/12 wins against both references, a lower median paired time for every prompt and matching outputs before considering promotion.
* Other apps stayed open. The machine reported about 9 GB of system swap in use. Some local test compilation overlapped the runs. GPU trials ran sequentially. Short runs on a shared machine vary, so small improvements are weak evidence. I edited the benchmark shell script while it was running. In the first feedback block and the 64-token block, that interrupted final validation after all 36 responses in each had been recorded. I rechecked both complete files, including 135 and 375 feedback events respectively with warm-ups. No measurements were dropped.

[Raw request records](requests.jsonl) · [Rendered prompts](inputs.json) · [Per-pair statistics](summary.json) · [Backend evidence](backend.txt) · [Reproduction](REPRODUCE.md)
