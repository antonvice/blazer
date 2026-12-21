# Adaptive MTP on 30 fresh chats · Qwen3.5-4B · M4

**The new worker decoded faster than stock MLX-LM on 23 of 30 prompts.** Its median paired gain was 7.9%, with a 95% bootstrap interval of +1.2% to +12.1%. Thirteen chats cleared 10%. The median gain fell to 0.8% at the 512-token cap. Keep adaptive MTP opt-in.

```bash
./qwen mlx --mtp-adaptive "Describe how to plan a weekend hike." 256
```

The CLI loads the existing MLX 4-bit target, the separate trained BF16 draft block and the [Mojo kernels](../../../experiments/affine_smart.mojo). Both heads share the quantized token weights. The existing `./qwen mlx` default is unchanged. Input and reply share 1,024 tokens.

[Data](chats.jsonl) · [Statistics](stats.json) · [Frozen sources](sources.json) · [Build and reproduce](../REPRODUCE.md) · [Earlier calibration and kernel tests](../README.md)

![Matched decode speeds at 128, 256 and 512 tokens](throughput.png)

| Output cap | Mojo tok/s | MLX-LM tok/s | Paired decode gain | Decode wins | Equal-length reply time saved |
|---|---:|---:|---:|---:|---:|
| 128 | 20.20 | 17.89 | +14.6% | 9/10 | +13.4% on 10 pairs |
| 256 | 19.55 | 18.03 | +6.5% | 7/10 | +7.1% on 10 pairs |
| 512 | 18.31 | 18.18 | +0.8% | 7/10 | +0.9% on 9 pairs |
| All | 19.19 | 18.06 | +7.9% | 23/30 | +6.9% on 29 pairs |

The two speed columns show separate medians. Each gain is the median of changes calculated per prompt. Throughput uses tokens and elapsed seconds after the first token. For equal output lengths, Mojo completed 23/29 requests sooner. The median time saved had a 95% bootstrap interval of +1.2% to +11.5%. One pair ended at 490 vs 512 tokens, so we excluded it only from the equal-length timing comparison.

Time to the first token was a median 577 ms on Mojo and 541 ms on stock. Each started first on 15 prompts. The paired change in first-token time was inconclusive. Worker timing includes tokenization, prefill, decode and detokenization, excluding load, warmup and the host wait for memory. The CLI prints the full answer on completion.

## Why wait before calibrating?

The [initial version](../README.md) estimated the cost of an ordinary token during the first burst of decoding. It turned off speculation in every long chat. The [revision](worker.patch) first runs 16 paired verifications and then measures three ordinary steps. The [Mojo decision](../../../experiments/affine_policy.mojo) checks elapsed cost and actual accepted tokens over eight-pass windows. Two overpriced windows, or one with at most two hits, stop speculation for the rest of that request.

The revised policy accepted 1,793 of 2,613 drafts (68.6%). Eight chats kept MTP active throughout. The other 22 switched at a median of 80 tokens. Of 8,938 generated tokens, 4,406 came after shutdown. On the 15 full-length replies with a single prefill chunk and an ordinary tail, the median ordinary cost estimate was 48.6 ms, compared with an estimated 55.4 ms later in the same replies.

![Every chat, launch order and token of shutdown](chats.png)

## Memory pressure and measurement limits

Each engine loaded alone for one measured prompt following a short warmup, then exited. The [launch records](progress.log) and monotonically ordered process intervals cover 60 workers. The runner waited a total of 19.3 minutes for normal macOS memory pressure. All 60 launches started at normal pressure. Three ended above normal. The 28 pairs ending at normal pressure for both workers retained a median +7.9% gain. Smaller batches release the weights between chats. The worker still allocated 2.81 GB in Metal.

Several other workloads were active on this Mac, including an unrelated model service. The [load samples](load.jsonl) show a pronounced change during the run. Alternating which engine ran first gave 15 pairs in each order. The median decode gain was +14.4% with stock first and +2.7% with Mojo first. Across successive groups of ten prompts the gains were +3.0%, +12.1% and +2.6%. Removing the single largest absolute change gave +7.7%. The interval captures variation across these pairs. It cannot remove timing bias caused by changing machine load.

These are 30 reviewed OpenAssistant opening turns across seven languages, disjoint by ID and text digest from the earlier trials. Inputs were 31–165 tokens including the template. We skipped all three prompts from the [interrupted run](interrupted/chats.jsonl), including the timed stock results. Every new pair reached 128 tokens or more. Low Power Mode remained on throughout. The earlier trial used different prompts and launch schedules. Their speedups cannot be subtracted to estimate the effect of calibration alone.

Both engines received identical prompt token IDs. Only 2/30 continuations matched stock token for token. There is no open-ended quality or numerical equivalence claim against MLX. On three separate [validation prompts](check.jsonl), delayed calibration, always-on speculation and ordinary Mojo decoding produced identical continuations. The [forced replay](../replay.json) checked both target rows and committed state. The [GPU microbenchmarks](../probe.jsonl) measured the shared recurrent and draft kernel changes independently.
