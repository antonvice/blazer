# Experiment 2: FP32 RMSNorm on Apple M4

Reproduce with `./rmsnorm/run.sh`. Nine interleaved timed trials per run, warm buffers, batch one, 50,000 calls per trial; allocation and checks excluded. The baseline calls the installed ggml bare FP32 RMSNorm CPU operator directly. The NEON C and ARM64 assembly paths use four FP32 vector accumulators, the same reduction order and exact hardware sqrt/division. The installed source uses fp32 products with a wider accumulation. This compares bare normalizers, not fused RMSNorm+weight multiply, ggml graph scheduling, Metal, or model generation. Width 1,024 matches Qwen3.5-0.8B hidden width; other multiples of 16 probe scaling, not all deployed normalization shapes.

| Width | Installed ggml (ns) | NEON C (ns) | AArch64 asm (ns) |
|---:|---:|---:|---:|
| 128 | 54.46–55.96 | 10.16–10.40 | 9.60–10.00 |
| 256 | 154.58–161.74 | 20.52–21.14 | 19.36–19.90 |
| 1,024 | 605.26–607.34 | 97.02–99.76 | 97.46–98.94 |
| 3,584 | 2136.86–2179.20 | 368.40–371.34 | 362.50–364.94 |

Ranges are the two run medians, not confidence intervals. Correctness: all outputs passed against an FP64 reference for zero, near-zero, sparse, high-amplitude and nominal synthetic arrays; worst observed absolute error across widths was 2.80e-6. The experiment does not establish parity on all real activations, exceptional floats, or all GGUFs. The two SIMD paths were approximately six times faster than this installed bare operator at width 1,024. Assembly beat NEON in one of the two runs and lost in the other on that width. Keep the compiler-friendly NEON candidate, profile the deployed graph and benchmark the already-present fused path before patching. The savings here are about half a microsecond per invocation, not six times more tokens per second.

Raw: [run 1](rmsnorm-20261212T191000Z.csv), [run 2](rmsnorm-20261212T191006Z.csv); same-stem host text files include compiler and ggml hashes.
