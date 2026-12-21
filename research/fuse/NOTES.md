# Reading Modular and checking the generated code

The following sources suggested experiments. The measured backend is the local MAX 26.7.0 installation. The online main branch can differ. See [build and source fingerprints](environment.txt) for the exact installed files.

| Source | Observation | Experiment |
|---|---|---|
| [Modular on Apple GPU support](https://www.modular.com/blog/modular-25-6-unifying-the-latest-gpus-from-nvidia-amd-and-apple) and [the team's Apple inference notes](https://forum.modular.com/t/max-models-can-now-run-on-apple-silicon-gpus/3283) | Mojo targets Apple GPUs. The team describes separate hardware paths for newer chips. | Compile for Apple M4 and check what this compiler actually emits. |
| [Structured Mojo Kernels](https://www.modular.com/blog/structured-mojo-kernels-part-2-the-three-pillars) and [the optimization guide](https://max.modular.com/develop/custom-ops-matmul/) | Data movement and tile ownership can be tuned independently of math. | Compare two rows sharing input loads with two adjacent lane groups each computing a different projection. Avoid a second copy of the weights. |
| [MAX GEMV](https://github.com/modular/modular/blob/main/max/kernels/src/linalg/gemv.mojo) and [the warp API](https://max.modular.com/api/mojo/max/gpu/primitives/warp/) | The vectorized GEMV code reduces partial products across lanes. Mojo exposes exchange primitives. | Process Q4_K blocks in registers. Exchange a gate and up result with one XOR shuffle and compute SwiGLU before the only store. |
| [Qwen3.5 DeltaNet](https://github.com/modular/modular/blob/main/max/python/max/pipelines/architectures/qwen3_5/layers/gated_deltanet.py) | Per-head normalization precedes the FP32 gate product and the output projection. | Fuse RMS, learned scale, SiLU and multiplication for one 128-element head per SIMD group. Keep the next matrix product separate to avoid recalculating a head's norm for every output row. Test its residual add independently. |
| Installed `max/nn/linear.py`, lines 1029–1078 | MAX checks the quantization configuration before optionally combining gate and up weights. | The new kernels read two existing GGUF weight buffers in one launch. This does not assume the installed MAX can run Q4_K. |

## Assembly boundary

I compiled a short Metal reference with `xcrun -sdk macosx metal -S -emit-llvm` for `rsqrt(simd_sum(x[i]))`. The compiler used `air.simd_sum.f32` and `air.fast_rsqrt.f32`. I then inspected Mojo's intermediate code with LLVM and tried those same primitives directly from Mojo. The [AIR inventory](air.tsv) counts static call sites in one compiled function. It does not measure native instructions, register spills, or elapsed time. Apple still compiles the final GPU program.

The two-row 32-lane FFN experiment changes just the sum primitive. The four-head normalization comparison changes both sum and reciprocal square root. Its result cannot separate those two effects. The checks include full logits because both changes can affect floating-point rounding. The active compute is on Metal, so an ARM64 assembly implementation on the CPU would also change the execution device. There is no CPU assembly speed claim in this study.
