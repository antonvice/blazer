# Memory and speed experiments on Apple M4

The accepted CPU build completed the fixed Qwen3.5-0.8B Q4_K_M workload **8.1% sooner** in a six-pair confirmation against the pinned, unmodified llama.cpp. It won all six pairs. Peak macOS physical footprint fell **63.8%** by the median paired change. Across both runs of the fixed workload the candidate won 10 of 12 latency pairs, with a median improvement of 8.3%. These results apply to batch one, four CPU threads, flash attention on, MTP off, and verified disk-backed weights on this Mac. [Confirmation samples](../research/mapped-repack/confirmation.json) · [Paired changes](../research/mapped-repack/confirmation-summary.json)

| Confirmation, six fresh servers per engine | llama.cpp | Accepted build |
|---|---:|---:|
| Combined time for a 128-token prompt and a 1,024-token prompt, 64 outputs each | 4.05 s | 3.71 s |
| Prompt processing, 128 / 1,024 input tokens | 459 / 420 tok/s | 481 / 469 tok/s |
| Generation after 128 / 1,024 input tokens | 101 / 95 tok/s | 106 / 100 tok/s |
| Peak physical footprint | 760 MiB | 281 MiB |
| Resident after the requests | 1,007 MiB | 1,042 MiB |
| Time from launch to ready, populated cache | 0.54 s | 0.75 s |

Each table entry is the median for one engine. Percentage changes are calculated within matched pairs before taking the median. The process memory counter measures the physical footprint macOS charges to the process. Clean, mapped weights can still occupy RAM. In this run resident size increased by 35 MiB while the charged footprint fell by about 480 MiB. [Confirmation chart and raw observations](../research/mapped-repack/confirmation.png)

## Independent prompts and the rejected vocabulary kernel

Three resident servers took turns generating 96 tokens on a geometry question, a Python request, and a conversation. Across twelve rounds the accepted build reached **106.6 tok/s** against **101.1** in llama.cpp, won ten rounds, and improved median paired throughput by **4.7%**. The three builds generated identical greedy tokens in every round. An independent six-round test with newly launched servers used 64- and 512-token prompts and 128 outputs each. In that test the accepted build took 10.34 s for the two requests versus 12.02 s in llama.cpp, with four latency wins. [Warm decode measurements](../research/q6-head/warm-decode.json) · [Independent lengths, memory and startup](../research/q6-head/holdout-summary.json)

![Matched warm generation throughput and fresh-server physical and resident memory](holdout.png)

The Q6_K challenger expanded the six-bit vocabulary weights into a second signed-byte layout. Mojo emitted ARM SDOT operations that could score eight rows without unpacking weights at each generation step. The 248,320 × 1,024 projection ran **1.91× faster** in eleven paired microbenchmarks and returned bit-identical FP32 outputs. The additional file costs **260 MiB** for this checkpoint. In the full engine the challenger won four of six fixed-workload pairs against the accepted build, two of six held-out request pairs against llama.cpp, and three of twelve warm decode rounds against llama.cpp. Its warm median was **95.1 tok/s**. We restored the accepted engine source and binaries, and retained the challenger as an experiment. It passed its own 816-step parity run, produced the same 48 MTP tokens with 32 accepted drafts, and correctly identified both test images. [Microbenchmark](q6-prototype.csv) · [Archived Mojo kernel](../research/q6-head/engine/packed_arm.mojo) · [Fixed-workload decision](../research/q6-head/result.json) · [Parity](../research/q6-head/parity.json) · [MTP and vision](../research/q6-head/features.json) · [Cache recovery](cache-integrity-q6.json)

## First fixed-workload run and implementation

The research loop promoted the file-backed CPU implementation as a memory improvement. In six alternating pairs against pristine llama.cpp, the median peak physical footprint fell from **770.1 MiB to 264.1 MiB**. Post-request resident size changed from **970.7 MiB to 948.4 MiB**. Repacking directly into anonymous memory charges those pages to the process. A verified disk-backed layout lets macOS share or reclaim clean weight pages. Both the physical accounting and the resident measurements matter when estimating how many engines a machine can run.

The median complete time for the two requests was **17.58 s** for llama.cpp and **16.02 s** for the candidate. The within-pair median change was **−8.4%**. Four pairs favored the candidate. The other two were 31.6% and 56.0% slower. The host was also running other workloads. This first run qualified on memory alone. Both engines ran substantially faster during the later confirmation on the identical workload.

![Paired latency, footprint and resident size](../research/mapped-repack/comparison.png)

The first Q4_K_M cache build wrote **497 MiB** of packed weights. In one cold observation, the server took **3.97 s** to become ready versus **1.47 s** in llama.cpp. Across the warm pairs, median readiness was **3.19 s** versus **2.24 s**. The sidecar files are local, disposable, and keyed to source weight contents and packing layout. The loader verifies their contents, publishes replacements atomically, and uses the ordinary in-memory pack when the cache is unavailable. Tests damaged one entry and removed another while two loaders started. Both recovered, and their outputs matched an unmodified reference. [Cold observation](packed-first.json) · [Cache recovery, concurrency and warm-hit tests](cache-integrity.json)

The optimized decoder matched all 816 held-out greedy steps. Every saved full logit row, token, text capture and recurrent snapshot matched byte for byte, on CPU and Metal for each of three 0.8B quantizations, and on CPU for the 4B and SmolLM2 checkpoints. A separate tokenizer audit decoded and re-tokenized every one of the 248,320 Qwen pieces and 49,152 SmolLM2 pieces under both special-token policies. The complete streams matched by rolling digest. [Exact inference checks](../research/mapped-repack/parity.json) · [Tokenizer observations](tokenizer.json)

Profiling the local Q4_K_M CPU server during a 1,024-token prompt put the Q4_K matrix-matrix kernel at the top of the compute samples. During generation, the Q6_K matrix-vector kernel led with 3,435 leaf samples, followed by the graph worker and Q4_K matrix-vector operations. The counts are samples across threads, excluding waiting system calls from the saved summary. They are not elapsed seconds. [CPU profile](cpu-profile.json) · [Mojo register-tiling experiments](MOJO.md)

The full experiment source, exact binaries' digests, warm request samples, and promotion decision are archived per trial. [First trial](../research/mapped-repack/result.json) · [Experiment ledger](../research/experiments.tsv) · [Reproduction protocol](../../program.md)

For Metal, MLX LM on this same Mac, and published M4 and M4 Max comparisons, see the earlier model report. Those tests use different devices, weight formats or workloads. The CPU experiments above compare identical GGUF inputs and pinned builds. [Metal, MLX and published engine results](../inference/REPORT.md)
