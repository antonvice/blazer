# FFN and tiling experiments

The calibration screens reuse six questions or fixed token fills. They selected one candidate before scoring. The [holdout](README.md) is the end-to-end test. The files below retain losing variants so another experiment can start from the same evidence.

## What changed on the GPU

**Decode.** The prior worker already projected the two halves of the FFN matrix together. A separate dispatch read both halves back, applied the SiLU gate and wrote 9,216 values. The [new Mojo kernel](../../experiments/qtip.mojo) assigns each SIMD group two matching pairs of up and gate rows. It reuses 16 activation bytes per lane across four rows, performs the reduction and writes just the two activated products. A 32-layer decode step falls from 484 to 452 GPU dispatches. The two halves of the weight file remain in place.

**Rounding.** The [first version](exp.patch) evaluated the exponential in Mojo. It matched the next token in the failing case, yet changed two of 9,216 final-layer activation values on the first decode step of the facts prompt. That changed 198,616 rounded logits. In the selected version the [Metal initialization kernel](../../experiments/trellis_rotate.h) evaluates SiLU using the original math over all 65,536 BF16 bit patterns once. Mojo reads the 128 KiB table by rounded gate bits and multiplies in BF16. Compare the [first replay](plan-1.jsonl) with the [table replay](lut-1.jsonl). The final [744 checkpoints](parity.jsonl) cover eight real trajectories. We compare at the reference precision and do not claim equality on untested inputs.

**Centering.** The packed decoder constructs half values from bytes with a fixed 1,078 offset. With 2,560 columns each lane sees 80 products. We correct the bias once per lane from the sum of the signed activations. Even using 1,279 as an upper bound, 80 × 127 × 1,279 is below 2²⁴, the FP32 integer precision limit. The selected plan keeps the old per-element correction for longer rows.

**Prompt processing.** The [Mojo matrix kernel](../../experiments/trellis_prefill.mojo) maps four SIMD groups to a 64-row tile. A 24-token tile divides those rows into four bands of 16. A 48-token tile uses two bands of 32 rows by two groups of 24 tokens. Both execute just the live 8×8 matrix fragments, padding the compiler's SIMD containers to a power of two. As before, the scale order follows the full prompt length. Only tile occupancy changes.

| Tokens left in a prompt chunk | Previous tile | Selected tile |
|---:|---:|---:|
| 1–16 | 16 | 16 |
| 17–24 | 32 | 24 |
| 25–32 | 32 | 32 |
| 33–48 | 64 | 48 |
| 49–64 | 64 | 64 |

Longer prompts still use full 64-token chunks followed by the remainder. A single-token sequence takes the decode kernel. The final vocabulary projection uses only the last prompt position.

## Calibration decisions

![GPU dispatches and response-length sensitivity](calibration.png)

IDs in these logs select the following independent options. Bit 1 fuses the gate, 2 delays bias correction for 2,560-column projections, 4 enables narrower tiles, 8 folds both residual additions into the mixer and FFN output projections, and 16 extends the delayed correction to those longer rows in bounded blocks.

| Plan | Change | [16-token cap](combined.jsonl) | [40-token cap](confirm.jsonl) |
|---:|---|---:|---:|
| 0 | Prior packed arithmetic | Control | Control |
| 4 | Only adaptive tiling | +2.3%, 7/12 | Unmeasured |
| **7** | **Gate fusion, centering and tiles** | **+7.1%, 9/12** | **+1.4%, 7/12** |
| 15 | Also fuse residual additions | +4.9%, 8/12 | −1.8%, 5/12 |
| 31 | Also delay correction on longer rows | +10.1%, 8/12 | −1.4%, 6/12 |

We selected 7 because it retained a majority of full-request wins at both caps. Its median decode time per token improved 2.9% and 2.2% in those screens. Plan 31 skipped 96 dispatches per step, yet its per-token time rose 4.8% on the longer screen. The separately collected [GPU timestamps](stages-7.jsonl) include encoder overhead. The 32-token case uses the same tile as before and is a check on timing variability.

### Other observations

- [Individual FFN options](decode.jsonl) ran each of four plans 12 times with eight output tokens. Gate fusion alone took 1.0% longer on complete requests. Centering alone saved 4.8%. Together they saved 0.5%. Do not add the individual improvements.
- [Tile boundaries](tiles.jsonl) tested 17, 24, 33, 40 and 48 prompt tokens, repeated four times with two output tokens. Median paired first-token latency fell 22.8% (20/20). Whole-request time fell 21.0% (19/20). This set intentionally hits the changed shapes.
- [Threadgroup and lookup tests](shape.jsonl) used a separate [prototype](shape.patch). IDs 8, 16, 32 and 64 in this file mean 32, 64, 256 and 512 threads instead of 128. IDs 128 and 256 mean two and eight output rows per SIMD group. IDs 512 and 1024 replace arithmetic reconstruction with a lookup for two-wide and four-wide weights. Neither lookup won any of eight comparisons. None of these modes advanced.
- [Single-copy mixed storage](mixed.jsonl) used a [separate worker](mixed.patch) with LAB_EXPAND_2=1. It replaced the two-wide packed matrices with signed bytes after upload. Its Metal allocation rose from 1.40 to 2.54 GB. Its best median decode time was 74.35 ms/token, versus 52.21 ms/token for the packed control in the earlier shape screen. Different runs and output limits make this a screening comparison. Within the mixed screen, plans 135 and 263 combined the fused plan with two and eight rows for expanded projections. We retained the lower-memory packed layout.
- The [screen summaries](screens.json) pair each question and round with plan zero in the same screen. Plan IDs for rejected prototypes are local to their files. The [previous patch](previous.patch) restores the earlier engine and shared benchmark scripts in a scratch copy.
