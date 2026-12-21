# Mojo versus hand assembly on Apple M4

For new kernels, start with Mojo and keep the current assembly as a benchmark. Both implementations reuse the activation across two weight rows, and both emit four ARM signed dot products (`sdot`) per pair of quantization blocks. At the tested matrix shapes, their median paired time differences were under 0.6% in each of two seven-run series. The clearest remaining assembly advantage was bare RMSNorm at width 1,024, about 3 ns per call.

## Measured times

Each cell is the median of seven process medians from the final series. Each process ran nine interleaved trials per variant. Lower is faster. The last column is the median of the seven **within-run** time differences, expressed as a percentage of the assembly time. A positive number means Mojo took longer. Calculating that column before aggregating preserves the pairing, so its sign can differ from the difference between the two displayed medians.

| Q4_0 × Q8_0 matvec, rows × columns | C/NEON two rows | Assembly two rows | Mojo two rows | Paired Mojo difference |
|---|---:|---:|---:|---:|
| 3,584 × 1,024 | 76.50 µs | 76.29 µs | 76.19 µs | +0.13% |
| 1,024 × 3,584 | 75.40 µs | 75.57 µs | 75.80 µs | +0.32% |
| 248,320 × 1,024 | 5,270.5 µs | 5,266.5 µs | 5,289.0 µs | +0.52% |

| Bare FP32 RMSNorm width | C/NEON | Assembly | Mojo SIMD | Mojo with NEON reduction | Paired tuned Mojo difference |
|---|---:|---:|---:|---:|---:|
| 128 | 10.02 ns | 9.48 ns | 9.84 ns | 9.40 ns | +0.43% |
| 256 | 20.68 ns | 19.74 ns | 20.26 ns | 19.68 ns | −0.20% |
| 1,024 | 101.10 ns | 99.80 ns | 103.42 ns | 102.76 ns | +2.84% |
| 3,584 | 362.14 ns | 362.92 ns | 368.62 ns | 364.64 ns | +0.62% |

The first series used an adjacent-pair reduction written in Mojo. Disassembly showed extra lane moves. The second series kept that variant in the benchmark and added one ARM `faddp` intrinsic with the same addition order. That closed most of the short-width gap. At width 1,024, handwritten assembly beat tuned Mojo in all seven runs, by 2.39–3.43%. At width 3,584 the winner varied. Neither series pinned the core, controlled temperature or established a bandwidth ceiling.

The installed single-row ggml symbol took 81.02 µs, 79.41 µs and 5,586.0 µs respectively on the three matrix shapes in the final series. The installed bare ggml RMSNorm took 648.08 ns at width 1,024 and uses wider accumulation. These comparisons cover synthetic CPU operators. Model dispatch, full-token latency, vision encoding and GPU prefill require their own measurements.

## Correctness and reproduction

The harnesses checked every matrix output against the scalar reference, including the shared odd-row fallback, and all five RMSNorm input families against FP64. The worst absolute errors for Mojo were 6.68e−6 for matvec and 2.80e−6 for RMSNorm. An additional native check compared output bytes with assembly on 70 dot cases including zero blocks, two-byte-aligned packed data and signed byte extremes, and 70 RMSNorm cases at positive multiples of 16. All matched bit for bit on those inputs.

On an M4, activate an environment with Mojo 1.2.0 and run the following from the repo root. The script uses the installed ggml source and libraries under `~/.unsloth/llama.cpp` by default. Set `GGML_SRC` and `GGML_LIBDIR` to select a different matching installation. [Official Mojo installation](https://mojolang.org/install/)

```sh
./mojo/run.sh
```

The runner compiles both languages at `-O3` for `apple-m4`, links the Mojo object into the C harnesses and writes both CSVs and host metadata to a timestamped folder. Compilation, allocation, and verification are outside the timed regions. The CSVs retain each process median, minimum, maximum and reference error.

- Final series with both RMSNorm reductions. [Matvec](mojo-20261212T195212Z/matvec.csv) · [RMSNorm](mojo-20261212T195212Z/rmsnorm.csv) · [Host and versions](mojo-20261212T195212Z/host.txt)
- Initial series before adding the NEON reduction. [Matvec](mojo-20261212T195039Z/matvec.csv) · [RMSNorm](mojo-20261212T195039Z/rmsnorm.csv) · [Host and versions](mojo-20261212T195039Z/host.txt)
