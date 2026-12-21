# What to test, in order

Scope: Qwen3.5-0.8B text inference on Apple Silicon; no claim of covering every llama.cpp backend or GGML format. Start with batch-1 CPU decode. Prefill, Metal and MLX are separate lanes. Pin the exact GGUF and llama.cpp revision; inventory actual tensor types and CPU dispatch before selecting a kernel. This hybrid has 18 linear/recurrent layers and six full attention layers, hidden width 1,024, MLP width 3,584, and 248,320 vocabulary entries.

| Area | Candidate experiments | What to measure / preserve |
|---|---|---|
| Quantized projection and output | Q4_0×Q8_0 one-, two-, four-row SDOT; also actual selected Q4_K/Q6_K/IQ4 variants or Q8_0; fused nibble unpack, scale, accumulate; compare FP16/BF16 kernels only where they're actually selected | Exact block layout, zero points and scales; warm and streaming matrix bandwidth, end-to-end decode |
| Output vocabulary layer | Stream tied embedding/head in row tiles; local top-k with final merge only when caller permits reduced output; compare packed layouts | Full logits initially; argmax ties; no approximation or vocabulary pruning in parity benchmarks |
| Activation quantization and memory | Fuse absmax and conversion where legal, one quantization per shared input and compatible format; try alignment, unroll, software prefetch, offline row interleave and thresholded thread splits | Repacking/startup costs, RAM delta, saturation and rounding; report cold separately |
| MLP | Gate/up matvec sharing; SiLU×up; immediate reuse by down projection; fuse residual where legal | FP32 reference, activation traffic, branch and tails |
| Gated DeltaNet | Fused causal depthwise convolution+SiLU, Q/K normalizations, gate transforms, recurrent state prediction/rank-one update/output, per-head tiling, output RMS/gate | State parity over 1/32/128/512 tokens, layout and state bandwidth; never change numerical recurrence silently |
| Full attention | Fuse Q/K normalization and RoPE when legal; write K/V directly in layout used by decode; head-group reuse, online softmax, masked score/value accumulation and output gate | Causal and position handling, GQA, long-context stability, KV precision; no context truncation |
| Generic elementwise | RMSNorm with or without residual, add/mul, sigmoid/SwiGLU, exp/softmax, casts, packing/transposes | Profile first; C intrinsics often generate identical instructions. Keep stable accumulation and test edge inputs |
| Prefill | Packed GEMM, cache tiling, ARM I8MM/SMMLA when supported, chunked attention and DeltaNet, compare Accelerate or Metal | Same quantization and precision; report prompt tok/s separately from decode |
| Scheduling | Persistent workers, row tiles and per-head partitioning, fewer barriers/dispatches, avoid intermediate allocations | 1/2/4 threads, idle thermal state, time-to-first-token and end-to-end throughput |
| Optional Metal path | Benchmark stock separately; profile weight reads, dispatches and fused GPU kernels via Metal, not ARM assembly | Comparable model/context; avoid calling GPU speedup an assembly result |

## Upstream acceptance gate

1. Capture a pinned llama.cpp CPU run first, then profile it. A kernel in ggml's source isn't necessarily the one reached by the active build or chosen tensor layout.
2. Patch only the selected batch-1 path in an isolated worktree, with the original dispatch kept as fallback and a runtime feature guard. Preserve prefill, unsupported CPU and quant-format behavior. Use a toggle to compare in the same executable if practical. Compare C two-row to assembly two-row before assuming the benefit is assembly.
3. Validate representative logits, greedy agreement, recurrent state and odd tails on identical tokens. Test varied inputs/contexts. No skipping output work in one version.
4. Run stock and modified llama-bench on the same model hash, thread counts, build options and prefilled context. Start with `-ngl 0`, separate prompt vs token generation. Record distributions, host/compiler and thermal conditions. Break down sustained vs warm results. Stock Metal is the practical second baseline, not a CPU kernel control.
5. Only keep wins that survive an end-to-end run and exceed run-to-run noise. Compare approximate weight bandwidth against a measured streaming baseline before spending time on instruction scheduling.

Sources: [Qwen checkpoint config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json), [ggml ARM kernels](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/arm/quants.c), [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench).
