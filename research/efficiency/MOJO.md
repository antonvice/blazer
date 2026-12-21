# Specializing the recurrent update on Apple M4

The Qwen3.5 CPU probe reports a state width of 128. Each value head has 128 independent rows of 128 FP32 values. A row depends on its own preceding token state. The key and query are shared across rows. The reference performs four vector dot-product accumulations and a specific pairwise final reduction. The order of that reduction is observable in logits and recurrent snapshots.

Mojo 1.2.0 can specialize a dimension at compile time and expand fixed loops with `comptime for`. Its `SIMD[.float32, 4]` corresponds to a four-value FP32 vector on this target. We kept the four original dot-product lanes and emitted an FMA for each multiply-accumulate. The existing generic implementation handles other widths. Replay and multiple-snapshot paths still use the pinned backend. [Mojo compile-time specialization](https://mojolang.org/docs/manual/metaprogramming/) · [Mojo SIMD types](https://mojolang.org/docs/reference/cheat-sheets/types-and-literals/)

| M4 implementation | Measured single-token speed relative to existing Mojo | 128-token speed, tiles of four | Vector stack instructions in the generated specialization |
|---|---:|---:|---:|
| Keep an entire row across tokens | 0.48× | 0.67× | 150 |
| Share loads across two adjacent rows | 1.29× | 1.27× | 0 |
| Share loads across four adjacent rows | 1.49× | 1.41× | 0 |
| Share loads across eight adjacent rows | 1.42× | 1.36× | 47 |

Each value is the median of nine within-process paired ratios in a single process. The harness compares every output element and final state byte for 1, 2, 8, 31 and 128 tokens with separate Q, K, V and output strides. Disassembly counts refer to static Q-register load/store instructions directly referencing the stack inside the exported function, and exclude runtime execution counts. The four-row function contained 48 `fmla` instructions. Increasing the amount of state kept in registers had the opposite of the intended effect in the first trial. [Raw paired timings](delta-tiles.csv) · [Object digests and instruction counts](delta-codegen.json) · [Harness](../../experiments/delta_tile.cpp)

The break-even question for hand assembly is specific. The current four-row unroll already emits the intended vector instruction with no explicit Q-register stack traffic. A handwritten schedule needs to beat that version in the same row update and improve full-model timing. The existing Q6_K kernel keeps one explicit ARM multiply where fused contraction changes the reference rounding. [Q6_K implementation](../../engine/packed_arm.mojo)
