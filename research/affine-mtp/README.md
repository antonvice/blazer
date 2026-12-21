# Qwen3.5-4B on M4 with two-token verification

**Keep MTP opt-in.** Our MTP worker finished earlier than stock MLX-LM on 21 of 30 chats. It saved a median 15.7% per prompt, with at least 10% saved on 16 chats. Turning on MTP in our own engine saved a median 1.9% and won 16 of 30. Both estimates have wide intervals.

```bash
./qwen mlx --mtp "Why do some clouds look dark?" 48
./qwen mlx "Why do some clouds look dark?" 48
```

The first command adds a trained BF16 draft block to the existing MLX 4-bit group-64 model. The second is the ordinary tiled Mojo worker. Both are greedy one-shot commands with a shared 1,024-token input and output budget. The MTP file contains an embedding table that we skip. Both heads use the 4-bit target's tied weights. The [launch log](progress.log) shows 2.81 GB allocated in Metal for MTP and 2.50 GB for ordinary Mojo. These figures exclude other process memory.

[Reproduce and inspect the implementation](REPRODUCE.md) · [Mojo kernels](../../experiments/affine_mtp.mojo) · [Head loader](../../experiments/affine_mtp.h) · [Worker changes](worker.patch) · [Timing records](chats.jsonl) · [Statistics](stats.json)

![Median performance and paired uncertainty intervals](summary.png)

## Which part got faster?

| Compared with | Median decode gain | Decode wins | Median reply time saved | Reply wins |
|---|---:|---:|---:|---:|
| Stock MLX-LM | +20.4% [−17.0, +78.0] | 19/30 | +15.7% [−25.6, +45.1] | 21/30 |
| Ordinary Mojo | +5.7% [−7.4, +16.4] | 17/30 | +1.9% [−8.8, +14.3] | 16/30 |

The chart shows independent medians. The table first computes a change for each prompt, then takes the median. Positive numbers favor MTP. Intervals resample the six five-prompt blocks 10,000 times. The first token precedes speculation on every input in this set. The prefill kernels are unchanged, so this experiment gives no reason to credit MTP for first-token fluctuations.

- **Target passes.** The head proposed 793 tokens and the target accepted 601 (75.8%). After the initial token, ordinary decoding required 1,410 target calls. MTP needed 793 paired calls and 16 one-token tails, a 42.6% reduction. Each paired call still performs two rows of work.
- **Cost.** A proposal averaged 37.3 ms and verification averaged 202.1 ms. Drafting, extra recurrent work and preserving state consumed much of the gain. The next useful experiment is to remove the full recurrent-state copy per pair while retaining exact rollback.
- **Fusion alone.** In a separate [projection test](projections.jsonl), the Mojo kernel shared the weight read between both tokens. Across all 129 target projections it won 13/16 paired GPU timings with 19.0% median time saved. The two-row control took a median 216.8 ms, fused 179.7 ms. The untimed check matched all 2,760,704 output values byte for byte. This test used synthetic activations and real weights.

## What the 30 chats tell us

![Per-chat reply times and draft acceptance](pairs.png)

The [frozen sample](sources.json) contains reviewed human opening turns from OpenAssistant, disjoint by message ID and trimmed text hash from 18 previous source manifests. It includes 13 Spanish, 12 English and one each in German, Basque, Chinese, Russian and Polish. Unseen refers to this project's benchmark history. Inputs were 16–45 tokens including the template, median 26. All 90 replies reached the 48-token cap. Longer replies, multi-turn sessions and concurrency remain outside this study.

We rotated all six engine orders on one Apple M4 in Low Power Mode. Launch timestamps confirm that the 18 processes ran one at a time. No prompt reuse, startup, warmup or interprocess I/O is included. Each complete reply includes tokenization, prompt processing, generation and text conversion. Decode rate is 47 tokens divided by seconds after the first token. Stock MLX-LM used its unmodified Python streaming adapter. Both Mojo workers used the native Metal host.

System load changed substantially. [Partial system samples](load.jsonl) started after the first three launches and recorded one-minute load averages from 4.0 to 33.6 on ten logical CPUs. This doesn't identify the cause of a particular timing. Median time saved against MLX-LM by block was +48.3%, +3.9%, +31.5%, +13.2%, −38.1% and +3.3%. Dropping one block at a time moves the overall estimate from +3.9% to +30.9%. Keep all six blocks and repeat on a quiet machine before making performance promises.

### Correctness

All three workers received the same input IDs and passed 12/12 short answer checks. MTP reproduced all 1,440 ordinary Mojo output tokens. The [forced replay](replay.json) matched both 248,320-element logit vectors and both normalized hidden rows in each of 16 pairs. Committed convolution, recurrent state and active KV bytes matched after eight acceptances and eight deliberate rejections.

Stock MLX-LM agreed token for token on 18/30 chats. On those 18, the MTP worker finished sooner on 14 with median time saved of 24.7%. The subset is descriptive. This run does not establish numerical parity with stock MLX or grade open-ended answer quality.

The [boundary suite](edges.jsonl) matched ordinary Mojo on all ten cases. It covered one- and two-token tails, 63/64/65/129-token inputs, exactly 1,024 combined tokens, overflow, empty input and a zero output cap.
