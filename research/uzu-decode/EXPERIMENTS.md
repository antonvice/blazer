# Can more rows share a packed activation?

The [trial](README.md) tests one decision. Keep the compressed model intact and let one SIMD group produce eight projection rows per pass. This reduces activation loads and loop overhead. The number of weights read and trellis hashes computed per token stays the same.

## What the kernels do

This checkpoint stores QTIP Gaussian tape 2. “2/6” below means two signed levels per state and six bits per transition. The 4/6, 4/7 and 4/8 formats produce four levels from each state. No {-1, 0, +1} approximation is involved. The [Mojo stream](../../experiments/qtip.mojo) loads 16 signed activations per lane, reconstructs overlapping states, turns packed bytes into exact half values and accumulates in FP32.

The [specializations](../../experiments/trellis_rows.mojo) use eight rows on all four formats. On the gate/up path these are four corresponding pairs separated by 9,216 rows. The activation table and BF16 rounding are unchanged. For the 248,320-row vocabulary matrix the worker still evaluates every row. The [dispatch code](../../experiments/trellis.mm) uses four SIMD groups per threadgroup for the vocabulary head and one for transformer projections. All matrices here have row counts divisible by eight. The code is specific to the pinned M4 worker.

## Selection record

![Row count and full-request calibration](kernels.png)

1. The [first arithmetic sweep](inner.jsonl) looked promising for two independent accumulators. A [rotated repeat](rotate.jsonl) and [interleaved layout test](bracket.jsonl) exposed sensitivity to GPU timing. We stopped picking winners from totals collected in a fixed sequence.
2. The [layout sweep](layout.jsonl) and [row sweep](rows.jsonl) interleave variants within the same projection group. Each variant processes all 129 matrices, grouped by role and format. Every sweep checks 1,091,776 stored output values against four-row Mojo on a fixed signed input. The gate includes BF16 rounding. The [harness](../../experiments/trellis_decode.mm) checks equality after every command buffer. These are GPU intervals, separate from the complete model.
3. In the last sweep, eight rows at 128 threads saved 13.5% on the vocabulary projection. At 32 threads the eight-row kernel saved 15.1% on 4/8 gate/up, 5.7% on 2/6 gate/up and 1.4% on 4/8 down. Sixteen rows cost 39.6% extra on 2/6 down at 128 threads. These are medians of 20 paired comparisons per cell. The sweep does not identify the hardware cause.
4. An [alternate weight layout](aligned/trial.patch) realigned four-wide states on the GPU during load, then used that single buffer for both prefill and decode. Its [replay](aligned/parity.jsonl) matched. Despite some good projection timings, it raised Metal allocation from 1.40 to 1.97 GB and took 6.7% longer on the median paired [complete request](aligned/calibration.jsonl). It won only four of twelve. Rejected.
5. The [compact screen](reuse.jsonl) keeps the original storage. A request bit mask selected vocabulary (1), gate/up (2), mixer input (4) and both output projections (8). Zero selected the four-row control. Masks 1, 2, 4 and 7 won 4, 6, 6 and 3 of 12 complete requests. Mask 15 won 10 and saved a median 4.2% at a ten-token cap. The [partial variant](partial/parity.jsonl) and [all-projection variant](parity.jsonl) passed the same replay.
6. We sent mask 15 to a separate [24-token confirmation](calibration.jsonl) and the [30-question holdout](README.md). The [kernel statistics](kernels.json) include both calibration lengths. Only the fresh holdout decides promotion.

## Reading the measurements

The short screen rotates six variants per prompt and reverses order on the second pass. The 24-token confirmation runs the previous worker, new worker, new worker and previous worker in separate processes, reversing the question order on the return leg. Each launch gets an eight-token warm-up. All calibration responses must match the previous worker's token IDs. The [stage profile](stages-lab.jsonl) uses a separate encoder per operation, with 12 prefills and 24 one-token steps per worker. Rates, memory, stop behavior and confidence intervals for real chats come from the separate holdout.

Labels in the raw sweeps describe prototypes. `short` halves the activation window. `narrow`, `big` and `maxrows` select two, eight and sixteen rows. `small` and `tiny` select 64 and 32 threads. `wide` uses an aligned 64-bit window per 16 columns. `early` corrects the bias in blocks on long rows. `half`, `byte`, `bits`, `split`, `pair`, `lane`, `intsum` and `raw` test activation precision, byte conversion, extraction, accumulators, explicit FMA, delayed casts, integer reduction and a narrower mask. `shift` leaves the centered path unchanged. No projection microbenchmark sets the release default.
