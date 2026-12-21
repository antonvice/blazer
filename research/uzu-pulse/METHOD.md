# Packed projection and dispatch experiments

## The candidate

The baseline is the worker installed after the [previous study](../uzu-lanes/README.md), using layered prefill, the two-checkpoint session implementation, fused gate/up and eight-row packed decode. The recurrent scan is off. The benchmark sends independent requests with no session IDs. All versions run one sequence. The specific Mirai Qwen3.5-4B-S conversion uses QTIP Gaussian tape 2. No weights were requantized, duplicated for decode or pruned.

We implemented the following combination from the calibration sweep.

* **Gate/up.** For the 2/6 format (two values per state, six bits per transition), the [Mojo loop](../../experiments/qtip.mojo) can keep 16 signed activation bytes as exactly representable FP16 values and convert them when accumulating. Dot products and the bias correction remain FP32. For 4/6, 4/7 and 4/8 the kernel treats the four existing 16-bit words as a single 64-bit window, aligns the window once and extracts four overlapping states. The same 64-bit path serves the matching mixer input matrices. Every SwiGLU pair still uses the original BF16 activation table.
* **Vocabulary.** The full 248,320 rows of the 2/6 output head still use the [eight-row Mojo kernel](../../experiments/trellis_rows.mojo). The [scheduler](../../experiments/trellis.mm) launches two SIMD groups per threadgroup instead of four, with no shortlist. The compiler variants that specialize the stride or change the vocabulary arithmetic remain in the research files.
* **Dispatch.** The CPU commits the first two transformer blocks to the Metal queue, then encodes the remaining 30 blocks and head. The second buffer follows the first on the same queue. The host waits once for the result and checks both buffers. The split is limited to single-token operation outside prefill. It gives the GPU a chance to work during encoding. There is no speculative token and no GPU-resident copy of the embedding table.

The new worker records the GPU interval from the first buffer's start to the last buffer's end, including any gap. The gap can be inspected in the diagnostic log. Subtracting this interval from the worker's request duration captures time outside the recorded GPU spans, including tokenization, CPU dispatch and host waits. It cannot measure CPU utilization, DRAM bandwidth, or GPU occupancy.

After scoring, we checked a clean build against the libraries used in the run. The first rebuild changed the byte hashes of 16 existing kernels. For example, the compiler changed the extraction order of activation and weight elements for 2/6 output rows. We moved the unchanged path's FP32 cast before element selection. The final clean build reproduced all [128 timed-build Mojo libraries](libraries.sha256) byte for byte, including all seven new specializations. This is a build check. The experiment exercises a subset of the available kernels.

## Calibration log

The [standalone sweep](sweep.mm) runs one loaded model. It traverses all 32 gate/up matrices, 32 mixer inputs and the head on a fixed signed activation. Each measurement covers one role and tape format. The harness compares every stored float against the original packed kernel before logging its GPU interval. This is a fixed-input accuracy test, distinct from full replay. It reverses and rotates variant order across passes.

| Pass | Changes | Comparisons per cell |
|---|---|---:|
| [First](sweep-stats.json) | Table reads, dot intrinsics, vector epilogue, column specialization, split accumulation and group sizes | 14 |
| [Second](sweep2-stats.json) | Fixed stride, 64-bit extraction, half activation storage, FMA, four accumulation chains and combinations | 18 |
| [Third](sweep3-stats.json) | Repeat across different threadgroup sizes including repeated baseline configurations | 24 |

The [generator](generate.mjs) preserves the exact experiments. A suffix such as `-64` specifies threads per group. Plain `base` uses 128 for vocabulary and 32 elsewhere. The `read` lookup table lost badly. The head's first dot-product result did not persist in the second sweep. A 64-bit window repeatedly helped 4/6 and 4/7. Half storage for the 2/6 FFN won 13/18 in the second sweep but only saved 1.0% in the third. Some identical kernel controls also differed by several percent.

We used a [scratch worker](probe.patch) for [ten configurations at 16 tokens](screen-stats.json), then [five configurations at 24 tokens](combine-stats.json). Six reused development prompts ran in both directions. Order rotates within each input. All arms must match input and output ID hashes. Each pass reuses the same loaded weights. This is a selection exercise. The 30-question trial uses separate executables and excludes these prompts.

| Bit | Scratch experiment |
|---:|---|
| 1 | Fix the head's column count and tape stride at compile time |
| 2 | Half activation storage on 2/6 gate/up, 64-bit extraction on 4/6 and 4/7 gate/up |
| 4 | 64-bit extraction on 4/6 and 4/7 mixer inputs |
| 8 | Fuse the residual addition with the next RMSNorm |
| 16 | Fuse the residual into the eight-row output projection |
| 32 | Submit the first two layers early |
| 64 | Half activation storage for the head |
| 128 | 64-thread groups for all eight-row projections |
| 256 | 64-bit extraction for 4/8 gate/up and mixer input |
| 512 | 64-thread groups for the head only |

The two [residual variants](join.mojo) removed 64 launches per generated token. Both passed the two short trajectory checks. Neither improved the median complete request at 16 tokens. We selected mask 806 (2 + 4 + 32 + 256 + 512) with seven wins in twelve 24-token comparisons and 0.95% median paired savings. The scratch bit mask is absent from the final worker.

## What the clocks mean

See the [fixed protocol](protocol.md). Timing begins before loopback HTTP submission and ends when the full response body arrives. Stock uses its own server. Both lab workers use the same Node adapter. The lab clock for first token includes tokenization. Uzu reports a rounded backend clock. Separate one-token probes show time outside each clock. Backend duration is estimated from Uzu's logged first-token time plus (tokens − 1) divided by the logged decode rate. See the [prior source audit](../uzu-lanes/METHOD.md#long-chat-comparison) for stop-token counting and the rate convention. The lab native clock excludes the adapter. The stock API exposes the answer text and token counts, without per-token IDs.

Stage profiles split encoders and run on a separate set of inputs. Process memory is the sampled worker physical footprint after requests, in decimal GB, excluding the Node adapter. The measurements are for this M4 and checkpoint. No wider claims about models, machines, or simultaneous users follow from them.
