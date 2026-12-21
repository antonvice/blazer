# Experiment notes

## Numerical rules

The pinned Mirai Qwen3.5-4B-S worker computes 24 recurrent and eight attention blocks. The projection epilogue uses different associations for its floating-point scale factors at different prompt lengths. The order can change the BF16 result and all subsequent state. Prompt attention and single-token decode also use different paths.

For input lengths of 65–256 the two scale orders for the 2,560-row projections alternate every 32 tokens. The [prefix code](../../experiments/trellis_prefix.h) retains an alternate snapshot as needed. For example, at 71 → 101 → 135 tokens the first two turns have incompatible arithmetic. Turn three can restore the state at token 71 and process the remaining 64. It must check the full token prefix and all the original mode bits. A transcript edit clears the alternate. Once the prompt exceeds 256 tokens only one order remains, and the extra state is released. The two named session slots still evict the least recently used conversation. A reset drops both checkpoints.

The extra checkpoint adds up to about 59 MB of state payload per affected session while the two modes alternate. This estimate follows the [prior allocation calculation](../uzu-prompt/METHOD.md#what-changed) and excludes allocator capacity. The long-chat process measurements use no session IDs, so they exclude this extra memory. No idle-time model passes are performed.

## Why split the recurrent stage

The previous prefill ran 32 threadgroups. Each group iterated over all prompt tokens and repeatedly read and wrote the state matrix, with three group barriers per token. Only the token dimension is sequential within each independent row. The candidate uses three dispatches per recurrent layer.

1. [Metal coefficient preparation](../../experiments/trellis.metal) computes normalized query/key vectors and gate coefficients once per token and pair of heads, in place after convolution.
2. The [Mojo scan](../../experiments/trellis_scan.mojo) distributes 4,096 independent state rows across 1,024 SIMD groups. Each lane owns four adjacent values of each of four state rows. It carries those values through the prompt, writing the final state once. Four output values are stored together.
3. Metal rounds those values to BF16 before computing the original 128-element RMS reduction and output gating. The matching BF16 boundary matters. The one-token generation path is unchanged.

For comparison, [MLX-LM v0.31.3](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/models/gated_delta.py#L35-L83) also keeps part of a state row in each lane while traversing the sequence. Our kernel shares a query and key across four rows and uses the same dot and fused update operations as this Uzu replay. The row count trades activation reuse against the amount of live state. [Apple's shader core discussion](https://developer.apple.com/videos/play/tech-talks/111375/) explains why register lifetimes matter. We measured elapsed GPU time, with no direct measure of occupancy, register spills or bandwidth.

We checked all 24 FP32 recurrence states, convolution histories, BF16-rounded logits and greedy decisions against instrumented Uzu on eight forced trajectories. The [744 records](parity.jsonl) and [trace digests](trace-hashes.json) match the earlier archive. The longest two replay trajectories have 128 and 512 generated tokens. These checks constrain numerical behavior on the recorded inputs. They cannot prove equality for every prompt.

## Calibration

The [screen](screen.mjs) uses six development chats and two synthetic lengths. It rotates arm order and reverses prompt order on alternate passes. It hashes token IDs, 57 end-of-prompt buffer fingerprints and the generated sequence, aborting on mismatch. Diagnostic step timings include separate encoders and a reduction for split projections. Stage totals are summed across the network. Internal first-token timing ends before the fingerprint checks. Entire request times in this screen include those checks. Normal benchmark calls disable fingerprints and stage timestamps.

| File | Question |
|---|---|
| [Initial trial](initial.jsonl) | Do shared-memory address swizzling, pre-transposed activations or independent recurrent rows improve two-token requests? |
| [Confirmation](confirm.jsonl) | Does combining the layouts with the first Mojo scan help eight-token requests? |
| [First scan](profile.log) | How does a two-row Mojo scan compare with the previous code and a Metal implementation? |
| [Width sweep](wide.log) | What happens at one, two, four or eight rows per SIMD group? |
| [Vector stores](vector.log) | Can a vector load/store and moving the rounding boundary into the gate reduce cost? |
| [Final screen](choice.jsonl) | How does four-row Mojo compare with Metal and the previous worker on eight-token replies? |

Time saved on complete requests was inconsistent in calibration. The extra transpose and the address swizzle stay in the research patches. The vectorized four-row variant beat the original recurrent stage on 15 of 16 profiles. Eight rows had slightly higher median savings but won on 13 of 16. Four rows were selected for the separate complete-request comparison. These are small samples with variable clocks.

## Conversation test

The [four six-turn scripts](threads.mjs) extend two development conversations from the previous cache experiment and add a Python and balcony gardening exchange. Each turn feeds the model's previous output back into the prompt, with an eight-token cap. The short replies intentionally exercise repeated rounding transitions. Each worker ran once in each order. The [log](threads.jsonl) stores prompt hashes, exact output IDs and hashes of the 57 per-buffer fingerprints. The latter cover logits, valid KV positions, convolution history and recurrence state. These are diagnostic fingerprints, separate from comparing all reference tensors in forced replay.

The [cache-only repeat](cache-only.jsonl) uses the same two orders and scripts with the scan disabled in both workers. The [analysis](analyze.mjs) checks that the input IDs, output IDs, cache lengths and state hashes match the corresponding runs with the scan enabled. First-token measurements include checkpoint saves and restores. They end before the diagnostic hashes are computed. The two repeats of each script are correlated.

## Long-chat comparison

See the [fixed protocol](protocol.md) and [prompt manifest](sources.json). The lab workers share one loopback adapter implementation. Stock runs its own server. HTTP timing ends at receipt of the response body. The worker first-token clock includes tokenization. Uzu logs a rounded internal clock. Neither measures streamed display latency. The approximate native comparison uses worker elapsed time and Uzu's logged first-token time plus output intervals divided by its rounded decode rate. The pinned [Uzu code](https://github.com/trymirai/uzu/blob/b5f88d15920063dbfc3230415877550fd22b37b2/crates/legacy/nagare/src/chat/token.rs#L519-L531) counts one fewer interval than output tokens. The [raw logs](server.log) and [one-token probes](one.jsonl) make server overhead visible. Post-request process footprints exclude our Node adapter and do not measure the peak of a cached conversation.

One response (row 640) ended naturally. The [stock log](server.log) records `finish=stop` after 423 tokens. The two lab workers returned 422 IDs with identical answer bytes to stock. In the [reference token loop](https://github.com/trymirai/uzu/blob/b5f88d15920063dbfc3230415877550fd22b37b2/crates/legacy/nagare/src/chat/token.rs#L277-L285) Uzu increments its counter before the stop test. The [lab loop](../../experiments/trellis.mm) exits before appending the stop ID. We preserve reported counts and show the 29 equal-count pairs separately. The stock HTTP API does not expose a token ID sequence for comparison.

The model is the same converted QTIP Gaussian tape checkpoint in all arms. This round covers Apple M4 only. No other GPU architecture, engine, model family or quantization is included.
