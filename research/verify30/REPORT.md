# Qwen3.5-4B on M4 · Four-position verification and 30 new documents

**Keep the existing compact MTP option with three draft tokens.** It finished 22 of 30 requests sooner than plain llama.cpp and 24 sooner than llama.cpp with the same draft depth. It delivered first text sooner than plain llama.cpp only 7 times. The new Mojo kernel slowed four-position verification by 6.9% and whole requests by 2.7% relative to our existing path. The CLI defaults are unchanged.

In a separate BF16 comparison, the existing engine with MTP finished all 30 requests sooner than MAX. Only seven pairs generated identical text. This measures time to a fixed token count, with no assessment of answer quality.

![Engine times, throughput and paired results](engines.png)

## What the comparisons mean

**Stock** means the unmodified [pinned Unsloth llama.cpp fork](../../engine/models.json) at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. The project also uses llama.cpp for its runtime. The Q4 tests use the same Q4_K_M GGUF target. Stock + MTP, existing MTP and the new variant all draft up to three tokens with the same Q4_K_M sidecar. Existing MTP enables the Metal draft shortlist of 65,536 tokens, automatic full-vocabulary fallback, and the Mojo graph for updating the draft cache. The new variant adds a four-position Q6_K output projection. Each full pass verifies one committed input and three guesses together.

| Paired comparison | First text time | Decode rate | Request time | Finished sooner | First text and decode both won |
|---|---:|---:|---:|---:|---:|
| Existing MTP vs plain llama.cpp | +6.3% | +18.2% | −7.7% | 22/30 | 7/30 |
| Existing MTP vs stock + MTP | −1.2% | +18.7% | −9.9% | 24/30 | 15/30 |
| Stock + MTP vs plain llama.cpp | +5.7% | +4.2% | +1.2% | 15/30 | 4/30 |
| New Q4 vs plain llama.cpp | +6.6% | +15.3% | −5.0% | 19/30 | 4/30 |
| New Q4 vs stock + MTP | +0.05% | +15.4% | −6.7% | 24/30 | 10/30 |
| New Q4 vs existing MTP | +2.5% | −2.7% | +2.7% | 10/30 | 3/30 |
| Existing BF16 + MTP vs MAX | −26.6% | +81.4% | −39.8% | 30/30 | 30/30 |

The percentages are medians of per-prompt ratios. A minus sign means less time or fewer tokens per second. The graph's pooled rates divide all decode tokens by total decode seconds. All four Q4 configurations returned byte-identical text across the 30 prompts. Summed across the set, plain Q4 took 526.2 seconds, stock + MTP 517.3, existing MTP 479.7 and the new variant 490.1. Existing MTP won in both halves against plain llama.cpp (12/15 and 10/15). Dropping any one task category still leaves a median time saving between 5.4% and 9.8%.

**MAX 26.7.0** used the original BF16 safetensors, GPU overlap scheduling and no draft head. It [rejected Q4_K](../4b-conversation/max.txt) in the local setup. Our BF16 target uses the GGUF conversion with a separate Q4_K_M draft head. No new Q4 verification kernel ran in this comparison. MAX received identical prompt token IDs in all 30 cases. Both engines returned 128 tokens. Our median request took 21.30 seconds versus 36.29 for MAX. Even the seven text matches favored our path (54.7% less time), but four were extraction tasks. Diverging generation paths change draft acceptance and cost. This is an engine configuration comparison, and the BF16 result cannot establish a Mojo kernel speedup.

## Where the wins came from

![Paired time saved per request](pairs.png)

| Task | Wins vs plain | Median time saved | Draft tokens accepted | Full draft vocabulary used | Median time drafting |
|---|---:|---:|---:|---:|---:|
| Advice | 4/5 | 10.1% | 331/898 (36.9%) | 0/5 | 1.77 s |
| Fiction | 3/5 | 2.9% | 333/889 (37.5%) | 2/5 | 2.11 s |
| Extraction | 5/5 | 30.1% | 446/556 (80.2%) | 0/5 | 1.11 s |
| Analysis | 5/5 | 5.7% | 363/802 (45.3%) | 0/5 | 1.72 s |
| Code | 5/5 | 10.8% | 362/810 (44.7%) | 0/5 | 1.72 s |
| Chinese reply | 0/5 | −3.8% | 319/938 (34.0%) | 5/5 | 3.17 s |

The existing path stayed compact for 23 replies and won 21, saving 10.1% at the median. It switched to the full draft vocabulary in seven and won just one, taking 3.8% longer. All five Chinese replies had 12 or 13 of their first 16 generated tokens outside the shortlist. Two fiction replies switched too. The draft stage took a median 3.04 seconds in the fallback group and 1.72 seconds in the compact group. The groups differ in task and acceptance, so the switch alone cannot explain the gap.

**Next experiment.** On fresh multilingual prompts, compare keeping full-vocabulary MTP with switching to ordinary decoding once the fallback fires. Record time spent drafting, accepted tokens, full verification cost and complete request time. Use the same target logit and recurrent state checks when changing modes. Choose by measured cost and coverage, avoiding a language-specific rule.

## What happened inside the GPU

The [graph trace](parity.json) counted 2.726 GB of logical quantized matrix weights per four-position target pass. Feed-forward layers contribute 1.371 GB (50.3%) including the down projections. The Q6_K vocabulary projection alone contributes 521.47 MB (19.1%). A packed matrix is counted once per graph operation. **These are logical bytes.** Cache hits, duplicate loads, reductions and actual DRAM transactions were not measured. Stock already has a Metal matrix kernel that reuses weights across positions.

The [first eight Mojo variants](../../experiments/verify4.mojo) tested one or two fused Q4_K gate/up rows with SwiGLU, and six ways to project the four hidden states through a 248,320 × 2,560 Q6_K matrix. They varied row count, packed load width and scaling order. [Dispatch](../../experiments/verify4_dispatch.inc) reuses ggml buffers and the Metal encoder, with shape, type, alignment and fusion checks. Three [follow-up variants](../../experiments/verify4_mma.mojo) use FP32 8×8 SIMD-group matrix instructions, split the reduction over four SIMD groups and combine partial sums in shared memory.

![Mojo GPU kernel tests and confirmed timings](verification.png)

1. **Isolated operators.** The [first screen](operators.json) rotated stock and the variants on two older captures for 84 measurements per variant. On two other captures with 56 alternating pairs, `narrow2` took 79.3% longer than stock and `ffn2` took 80.8% longer. The Q6_K logical throughput fell from 34.4 to 18.7 GB/s. These synchronized operator checks include dispatch and synchronization.
2. **Server selection.** On [four older conversations](calibration.json) repeated three times for 32 tokens, `narrow2` took 5.5% longer on four-position passes and `ffn2` took 21.6% longer. Both preserved all text and acceptance patterns. The selection rule advanced the less costly challenger to measure the impact on long requests.
3. **Held-out Q4 test.** The new kernel dispatched on 1,618 full passes. Both native paths made 4,893 proposals and accepted 2,154 with identical per-step batch sizes and acceptance counts on every prompt. Median four-position target time rose from 128.59 to 136.98 ms. Only 7/30 prompts improved on this measure. The total target stage grew 6.5% while recorded draft time fell 12.3% despite unchanged draft code. Scheduling and stage attribution remain uncertain. The client still measured a 2.7% overall loss.
4. **Separate matrix follow-up.** On the [older captures](mma.json), `mma2` was the best matrix variant. The independent stock comparison measured 18.54 vs 22.11 ms, a paired 17.1% penalty (10/56 wins). In the [short server retest](mma-calibration.json) its four-position time was 0.6% higher (6/12 wins), while complete requests took 4.6% less time (8/12 wins). First text arrived 3.7% earlier even though the change targets verification. This mixed result does not demonstrate a verification improvement. The 30-prompt comparison remained frozen.

**Correctness.** All candidates passed the operator error checks. On a separate 96-token chat, [narrow2](parity.json) and [mma2](mma-parity.json) each ran 37 full passes. For zero through three accepted proposals, each test checked 16 complete logit rows of 248,320 entries. Maximum absolute differences were 0.00000930 and 0.00001336. Greedy IDs, prompt activations, retained recurrent state and all 39 draft-cache snapshots matched their controls. Long timed runs checked output text and draft steps without dumping state.

## Scope and reproducibility

- Apple M4 MacBook Air, 32 GiB, macOS 26.6.2, Metal. One active request at a time, 4,096 context, temperature zero, thinking off, no prompt reuse, independent warmup. Each test measured a resident server over loopback. Compilation and model loading are excluded.
- [Thirty synthetic documents](prompts.json) were frozen by [SHA-256](frozen.sha256) before evaluation. They use 30 scenarios, repeated journal structure and six task templates, with five requests each. Inputs ranged from 577 to 895 tokens (median 732.5). The Chinese tasks request Chinese responses to English notes. These tests cover moderate documents. They do not measure multi-thousand-token contexts, real user traffic or completed answers beyond the 128-token cap.
- The 180 timed streams generated 23,040 tokens. Time to first text ends at the first nonempty streamed text. Decode rate uses 127 tokens divided by remaining client time through stream completion. All Q4 servers were resident together, with 24 different orders and six balancing orders. Each pair ran in both directions 15 times. MAX and our BF16 engine ran separately in two groups of 15, reversing order between groups.
- One observation per prompt and configuration. System swap in use was 9,728 MiB before the Q4 block and 13,787 MiB afterward. These are machine-wide snapshots. Resident memory pressure, temperature and background load may affect timing. The two native Q4 paths include stage logging and the challenger also logs dispatch markers. Small differences warrant repetition before changing defaults.

[Reproduce locally](REPRODUCE.md) · [Environment and swap readings](environment.txt) · [Rendered prompts and IDs](inputs.json) · [Stream results and hashes](requests.jsonl) · [Stage traces](stages.json) · [Paired statistics](summary.json) · [Model hashes](../q6/models.txt) · [File checksums](sha256.txt)
