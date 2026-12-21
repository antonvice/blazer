# Qwen3.5-4B on Apple M4 · Sustained decoding and shared memory

**Use fixed depth three for longer responses like the advice and story prompts. Keep ordinary generation available.** Across two runs of three prompts at three lengths, the fixed policy finished sooner than ordinary llama.cpp in 13 of 18 pairs. It won all 12 comparisons for the advice and story, and one of six for the Chinese article. First text arrived earlier only eight times. No defaults changed.

[Reproduce](REPRODUCE.md) · [Raw streams and timings](requests.jsonl) · [Paired comparisons](summary.json) · [Inputs and token IDs](inputs.json) · [MTP traces](policy.json) · [Matrix results](kernel.json) · [Checksums](sha256.txt)

## Do the gains last?

![Time saved on every repeated prompt and length](repeated.png)

The fixed-depth path and stock ran unchanged in both blocks. Together their 18 matched pairs give a **7.6% increase in pooled decode speed** and a reduction from 522.4 to 486.5 seconds in total request time. The median individual pair saved 14.2%. All results below include losses.

| Response length | Stock tok/s | Fixed three tok/s | Pooled speed gain | Finished sooner |
|---|---:|---:|---:|---:|
| 128 | 10.64 | 11.66 | 9.5% | 4/6 |
| 256 | 10.83 | 11.26 | 4.0% | 4/6 |
| 512 | 10.39 | 11.32 | 9.0% | 5/6 |
| All | 10.55 | 11.35 | 7.6% | 13/18 |

In the second run, the last 128 tokens of each 512-token reply still came out faster at fixed depth three. Rates for stock → fixed were 10.46 → 13.66 on advice, 10.77 → 11.48 on fiction and 8.88 → 9.70 on the article. The article was slower for its first half. This is one trace per task. The article took 58.16 seconds at fixed depth in the pilot versus 47.05 seconds on stock, then 53.18 versus 53.90 seconds in the repeat. The acceptance count was 231 both times.

![Four consecutive windows in a 512-token stream](segments.png)

## Does the new policy help?

**It saves proposals, but the missed opportunities to accept drafts are expensive.** The revised policy proposed 1,174 fewer tokens than fixed depth three and accepted 62 fewer. That required 62 extra target passes. It finished faster in four of nine direct pairs. Its best 512-token result was advice in 35.97 seconds versus 36.71 fixed and 47.41 stock. On the story it needed 49.32 seconds versus 42.57 fixed and 46.92 stock.

| Revised run, nine pairs each | First text time | Decode speed | Total time | Total time wins |
|---|---:|---:|---:|---:|
| Fixed three vs stock | +5.58% | +15.94% | −14.24% | 7/9 |
| Cost-aware vs stock | +22.66% | +2.56% | −0.85% | 5/9 |
| Cost-aware vs fixed three | +8.87% | −8.83% | +9.77% | 4/9 |

These are paired medians. Across the same nine replies, the pooled rates were 10.71 tok/s stock, 11.78 fixed and 11.43 cost-aware. The decision starts after prompt processing. The first-text results include ordinary run-to-run noise and the existing MTP setup. We cannot attribute the observed first-text differences to the decision itself.

![Responses by length in the revised run](throughput.png)

All 54 measured long streams hit their requested limits, generating 16,128 tokens. The 36 MTP replies matched the corresponding 18 stock replies exactly. The pilot policy beat fixed depth three on five of nine requests, with median time savings of 4.64%. Its nine replies used 1,489 post-prompt target calls. The revision reduced this to 1,392. The reversal against fixed depth shows why the pilot is included and why the policy remains experimental.

![Policy widths, observed score calibration and accepted drafts](policy.png)

The first proposed token was accepted on 91/370 passes with a score below 40%, and 297/297 at or above 90%. Repeated prefixes make those observations correlated. A median target pass took 125.5 ms. A draft token took 9.63 ms using the shortlist and 17.21 ms with full vocabulary. The advice stayed on the shortlist. Fiction switched to the full head after the first six passes per reply. The article used it throughout. Workloads differ, so these are observations about the streams and cannot isolate the effect of vocabulary size. The [earlier fallback test](../prompt/REPORT.md) also measured the cost in acceptance of forcing a shortlist.

## Run it locally

```sh
./qwen run --fresh --mtp-cost --tokens 256 "Plan a weekend itinerary for a family visiting Seattle."
./qwen serve --fresh --mtp-cost --port 8080
./qwen run --fresh --mtp-compact --mtp-tokens 3 --tokens 256 "Plan a weekend itinerary for a family visiting Seattle."
```

The experimental `--mtp-cost` policy works with the default 4B Q4_K_M target and the matching compact MTP sidecar on Metal. Use temperature zero with the server. The policy chooses one to three proposals per pass. Use `--mtp-tokens 2` to cap it at two. The older `--mtp-adaptive` policy is still available separately. Leave off `--fresh` when you want to reuse prompts between turns. Only fresh requests were measured here. The [CLI smoke test](../../experiments/adaptive_check.sh) matched the 12-token ordinary output at a cap of two and emitted no draft trace at a one-token budget.

## How the decision works

The [Mojo function](../../experiments/cost.mojo) estimates whether another draft token will save time. The [hook](../../experiments/cost.inc) measures drafting and target verification at the existing synchronization points. Draft timing spans the draft loop, including sampling. Verification timing runs from draft completion to entry into post-target processing. It includes host scheduling and excludes acceptance and subsequent cache work. These are host elapsed times. No extra GPU fence is inserted.

After drafting `w` tokens, let `P` be the product of the draft scores so far and `E` be one plus the sum of the successive products. The one accounts for the token the target can always return. Use `C = (hits + 2) / (attempts + 3)` at the next position, counting only attempts that reached it before rejection. Let `D` be observed cost per draft token and `V` observed cost per target pass. Extend the draft when

```text
P × C × (V + w × D) / E > D
```

Scores come from the top ten candidates in the pinned draft sampler. Treat them as confidence signals. Their product is a heuristic for acceptance. The full target verifies every proposed prefix. The hook only takes control of eligible single-sequence greedy drafts and respects the remaining output budget.

The first experiment (`long` in the data) measured widths three, two and one separately. It also charged the positive time increment for the next width, capped at one draft token's cost. A slow sample could leave a width untried for the rest of the request. On the full vocabulary, 990 of 1,069 pilot passes used just one draft. The revision pools target pass costs across widths. Its initial three passes and every twelfth pass starting at index 12 explore the largest allowed width. It smooths observations by giving each new sample 25% weight after clipping it to half through twice the previous estimate. History resets at request start and on a vocabulary change.

The [validator](../../experiments/sustained_stats.mjs) independently replays the decision margins, widths, remaining budgets and acceptance counts. Each trace row stores pass index, full-head flag, cap, width, kept tokens, draft and verify microseconds, up to three scores, and up to two decision margins in microseconds. Zero fills unused fields. A final single-token step can run without a draft.

## Shared activations

The [Mojo kernel](../../experiments/fused_air.mojo) handles contiguous Q4_K feed-forward gate and up matrices with 2,560 input features and 9,216 output features. Each 128-thread group stages 32 tokens × 64 half-precision values. Four SIMD groups reuse them to calculate 64 output channels together. The original register kernel loads each activation four times across these groups. The shared versions explicitly load it once. That is a source-level count. Cache behavior and actual DRAM traffic were not measured. See [Modular’s shared-memory guidance](https://github.com/modular/skills/blob/main/mojo-gpu-fundamentals/SKILL.md#shared-memory) and the [pinned Metal implementation](https://github.com/unslothai/llama.cpp/blob/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a/ggml/src/ggml-metal/kernels/mul_mm.metal).

The first screen compared a 4,096-byte buffer, a 4,608-byte padded buffer and two alternating padded buffers. The last design halves the number of barriers from 80 to 40. All three produced zero measured operator error against Metal at 32, 33, 48, 65, 112 and 512 tokens. At 31 and 513 tokens the guard correctly retained stock execution. Inputs were seeded activations and the real first-layer gate weights. Each timed shape used 15 rotations. Paired ratios compare calls from the same rotation, so they can differ from ratios of the displayed median times.

![Operator screen and first-text latency](tiles.png)

The single unpadded buffer had the best median paired ratio across lengths. It took 31.6%, 39.0% and 35.7% less time than the register kernel at 48, 112 and 512 tokens. Against stock, it took 3.5% longer, 11.9% longer and 0.4% less time respectively. At 512 it won only eight of 15 rotations.

In the server it ran 64 gate and up projections on every measured prompt. It delayed first text by 16.0% and increased total time by 9.4% at the median. It won first text once and total time three times in 16 pairs. All 16 reply texts matched. Both servers used fixed depth three with the same Metal library and four [chat prompts](../../experiments/conversation.json) in balanced orders. Only the candidate emitted dispatch traces. These six-token replies isolate startup and are excluded from the long-generation comparison.

### Follow-up with 8 × 8 blocks

I changed the shared layout to store each 8 × 8 matrix operand contiguously and repeated the screen. The new kernels used one 4,096-byte buffer or two alternating buffers. They both reproduced the operator results. The shared and register controls produced byte-identical compiled AIR programs across the two builds. The original shared kernel again cut 31–35% off the register version, but took 5.8–8.8% longer than stock. Its narrow 512-token lead in the first screen disappeared.

The two-buffer blocked layout won among the two new layouts. It still took 28.8–34.8% longer than stock in isolation. In a second 16-pair server check, it delayed first text by 9.45% and increased total time by 3.51%. The control finished sooner in 12/16 pairs. All 16 replies matched. This layout stays experimental.

Both selected layouts reproduced all 248,320 final logits byte for byte against the ordinary target at each of 48, 112 and 512 prompt tokens. That gives 12 comparisons per layout, with two normal passes and two synchronized diagnostic passes per input. Only the last position is scored. The last layer therefore takes the ordinary short-batch path in this check. The server trace separately confirmed all 32 layers dispatched the selected kernel. These checks do not test recurrent-state identity over long generations.

![Follow-up with contiguous blocks](blocked/tiles.png)

[Second screen and logits](blocked/kernel.json) · [Paired results](blocked/summary.json) · [Measured requests](blocked/requests.jsonl)

## Measurement limits

* Apple M4 with 32 GiB unified memory, macOS 26.6.2. The stock reference is the [unmodified pinned Unsloth llama.cpp fork](https://github.com/unslothai/llama.cpp/tree/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a), build 13146, with ordinary decoding. The native CLI uses Mojo graphs and the same backend for Metal, tokenization, sampling and serving. See [model SHA-256 values](../q6/models.txt). The two MTP modes share the compact draft head, vocabulary fallback and Mojo cache graph.
* Each run warmed the resident servers with one eight-token request per engine. The client streamed one request at a time over loopback, with four CPU threads, Metal, flash attention, a 4,096-token context, one slot, greedy sampling, thinking off, no prompt reuse and no context checkpoints. Each engine occupied each order position once per length and once per task. The revised run reversed each triplet. The pilot and revised runs use the same prompts. They are separate experiments with separate controls.
* First text measures request start to first nonempty text. Decode speed counts the remaining tokens divided by the time from first text through stream completion. Total time includes prompt processing. Each paired change is the median of per-request ratios minus one. Pooled speed divides all decoded tokens by all decode seconds. A long, slow request has more influence on the pool.
* The [three prompts](../../experiments/sustained_prompts.json) were fixed before the pilot. They cover advice, fiction and a Chinese science article. The nine cells per engine include repeated prefixes of the same three responses. The caps deliberately measure fixed amounts of generation and can cut off a sentence. Each cell ran once per experiment. Exact text compares SHA-256 of the decoded reply. It does not establish internal state equivalence or answer quality. The revised run additionally requested per-token timing reports from all three servers.
* This Mac was shared. The pilot started with 9,490.75 MiB of swap in use and the revised block with 9,474.75 MiB. A short compile overlapped part of the pilot. Timing noise, trace logging, thermal state and order effects can move small differences. No engine here was tested across machines or under concurrent traffic.
