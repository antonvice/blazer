# Tiled Mojo prefill for MLX weights on M4

**The tiled 4-bit worker saved a median 53.0% to first token and 17.3% over the complete request versus the earlier Mojo worker.** Against stock MLX-LM it finished earlier on 4 of 12 chats. That leaves no evidence of a consistent end-to-end lead.

```bash
./blazer mlx "What is 17 + 26? Reply with the number only." 16
```

This experimental one-shot command uses Qwen3.5-4B MLX 4-bit, the Mojo graph and our Metal worker. The cap defaults to 32 tokens. Input and output share a 1,024-token budget. The stock Python installation, default GGUF path and Mirai worker are unchanged.

[Per-request data](chats.jsonl) · [Summary and intervals](stats.json) · [Worker adaptation](worker.patch) · [Mojo kernel](../../experiments/affine_tile.mojo) · [Direct MLX operator](../../experiments/affine_mlx.h)

## Complete requests

![First-token and complete response latency by precision](chats.png)

| Weight | Worker | Median first token | Median 32-token reply | Median decode | Short checks |
|---|---|---:|---:|---:|---:|
| 4-bit | Previous Mojo | 844 ms | 2,773 ms | 16.24 tok/s | 12/12 |
| 4-bit | Tiled Mojo | 397 ms | 2,327 ms | 16.18 tok/s | 12/12 |
| 4-bit | MLX-LM | 436 ms | 2,360 ms | 16.31 tok/s | 12/12 |
| 2-bit | Previous Mojo | 771 ms | 2,218 ms | 23.67 tok/s | 0/12 |
| 2-bit | Tiled Mojo | 390 ms | 1,731 ms | 23.35 tok/s | 0/12 |
| 2-bit | MLX-LM | 368 ms | 1,648 ms | 24.29 tok/s | 0/12 |

Use the 4-bit checkpoint. The measured 2-bit conversion failed every check on all three paths. This observation applies to these files alone.

| Tiled 4-bit compared with | First token wins | Median paired time saved [95% interval] | Reply wins | Median paired time saved [95% interval] |
|---|---:|---:|---:|---:|
| Previous Mojo | 11/12 | 53.0% [47.8, 61.5] | 10/12 | 17.3% [11.3, 27.8] |
| MLX-LM | 8/12 | 3.7% [−7.1, 9.3] | 4/12 | −2.9% [−7.6, 5.9] |

The first table takes each column's median independently. The second compares the same prompt first, then takes the median of those percentages. The marginal medians favor tiled Mojo on 4-bit complete replies even though MLX-LM won eight of the pairs. The intervals resample the 12 prompt pairs 10,000 times. They describe prompt variation within one small run and exclude repeat-run and thermal uncertainty.

On 4-bit, tiled Mojo matched the first generated token on all 12 chats against both controls. The 32-token text matched 10/12 against previous Mojo and 8/12 against MLX-LM. Whole-model numerical parity remains open. Decode still takes roughly 1.9 seconds for the remaining 31 tokens. It is the larger target now.

### Protocol

Apple M4, low power mode on. One warmed process resident at a time. Three rotating orders with four chats and four separate short checks per worker and block. The [runner](run.mjs) checks the cached [OpenAssistant source](../uzu-early/sources.json) hash and token IDs. It reuses the ten [affine](../affine/README.md) chats plus the 64- and 120-token inputs from that corpus. This is a regression set. All 72 timed chats generated 32 tokens. The other 72 requests use [literal answers](../v0.01/checks.json) and a 16-token cap. Load, warmup and IPC are excluded. The MLX-LM reference uses the existing Python adapter. Both Mojo paths use the same compiled worker, toggled by `LAB_AFFINE_GEMV=1` for the control.

## What the kernels do

The worker formerly read the same packed weight matrix separately for every prompt token. Now 32 lanes use Apple 8×8 SIMD-group matrix operations to compute a 16-channel tile across multiple tokens. For batches of 17–64 tokens, four SIMD groups share a double-buffered activation tile and cover 64 channels at a time. Sixteen tokens use a smaller direct tile. Shorter batches, single-token decode and the last-token vocabulary projection keep the original GEMV. Incomplete tiles mask stores after all lanes have participated. The weights stay packed as 2- or 4-bit codes with a BF16 scale and bias per 64 values. Unpacked weights round to BF16 before FP32 accumulation to follow MLX's matrix path.

On the final 32-token 4-bit sweep, the sum of four projection medians fell from 13.07 to 5.56 ms. Stock MLX took 4.94 ms. Sharing both operands cost 6.72 ms in a separate direct BF16 trial versus 5.12 ms when sharing only activations. See the [alternate kernels](variants.mojo) and [timings](stats.json).

### Direct MLX C++ operator

![Time saved by the MLX C++ primitive, separated from complete replies](operator.png)

```cpp
#include "affine_mlx.h"
auto y = lab::affine_mm(x, packed_weight, scales, biases, 4);
mlx::core::eval(y);
```

This opt-in inference primitive schedules the Mojo library on MLX's default Metal stream. Run from the project root so it can find the libraries. It accepts BF16 activations shaped [M,K] or [1,M,K], uint32 weights [N,K/(32/bits)] and BF16 scale and bias arrays [N,K/64]. N and K must be divisible by 64 for the custom path. The wrapper dispatches 16-token tiles for M=15–16, 24-token tiles for M=33–48 and also M=17–24 at 2 bits. Other sizes and unsupported layouts use MLX's own group-64 affine operation. Only the base Apple M4 is selected. The separate full worker above uses FP32 activation buffers and its own dispatch choices.

The [probe](probe.cpp) uses the same real layer-zero packed arrays and deterministic, synthetic BF16 activations for both implementations. It measures synchronous C++ calls including dispatch, conversions and completion. Four roles cover the gate, down, recurrent input and output projections. Each time is the sum of four per-role medians. Orders rotate and reverse. The first screen uses 14 trials per shape and the other passes use 16. The policy test compares 17 lengths per precision, including lengths outside the tuning set. All 136 BF16 output arrays matched stock element by element, including fallback cases. Another 36 cases per precision in both ranks check offsets, strided views, tails and fallback. No system MLX files are patched.

## Reproduce

Use the existing [v0.01 setup](../v0.01/REPRODUCE.md) and [affine prerequisites](../affine/REPRODUCE.md) with the two pinned model directories, tokenizer GGUF, graph object, Metal assets, MLX 0.32.4, MLX-LM 0.32.2 and Mojo 1.2.0. Run from the project root with a clean LAB environment.

```bash
set -eu
a=research/affine-tile
d=.cache/affine-tile
bash "$a/build.sh"
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o .cache/native/blazer
./blazer mlx "Return only the two-letter country code for Japan." 16
out=$(mktemp -d "$d/run-XXXXXX")
for bits in 4 2; do
  "$d/probe" "$bits" test
  for pass in screen native tune policy; do
    "$d/probe" "$bits" "$pass" > "$out/$pass$bits.jsonl"
  done
done
node "$a/run.mjs" "$out/chats.jsonl"
node "$a/score.mjs" "$out"
node "$a/plot.mjs" "$out"
```

To recompute the archived statistics and SVGs without a GPU, run `node research/affine-tile/score.mjs` and `node research/affine-tile/plot.mjs` without arguments. PNG previews use rsvg-convert. [Checksums](sha256.txt) cover the source and evidence. [Local binary receipts](binaries.sha256) identify the M4 build.
