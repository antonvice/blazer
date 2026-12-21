# Qwen3.5-4B on M4 · recurrent Q5_K projection

**The new kernel helped one chat suite and tied on the held-out suite.** With `--mojo-qkv`, the median paired request took 2.61% less time than stock llama.cpp. The paired median decode improvement was 4.55%. Just one chat saved at least 10% at its three-run median. Eight new chats with a 128-token cap saved just 0.13% at the median. The default stays unchanged.

```bash
./qwen run --mojo-qkv --tokens 128 "How does a bicycle stay upright?"
./qwen serve --fresh --mojo-qkv --port 8080
```

The [CLI](../../engine/cli.mojo) selects the [experimental overlay](../../experiments/build_step.mjs) for this process. It checks the default model path, Metal, compatible options and required files. Use ordinary generation or the existing `--mtp-smart` setup. With smart MTP the Q5_K kernel is eligible for ordinary target positions, including the initial cost samples and steps after shutdown. Verification batches retain their existing dispatch. The [build instructions](REPRODUCE.md) include setup, the chat benchmarks and exact input checks.

I checked the [four CLI modes](cli-live.txt) with a 24-token balcony gardening prompt. Plain, Q5_K, smart MTP and both together produced the same text. The trace showed 0, 552, 0 and 96 Q5_K kernel launches respectively. The launcher [rejected nine incompatible settings](cli-checks.txt).

## Sixteen public chats at 64 output tokens

![Complete paired latency on 16 public chats](chats.png)

| Engine | Median first text | Pooled decode | Median request | Sum of 48 replies |
|---|---:|---:|---:|---:|
| Stock llama.cpp | 764 ms | 11.76 tok/s | 6.23 s | 298.68 s |
| Native without the overlay | 762 ms | 11.73 tok/s | 6.17 s | 299.44 s |
| Native with Mojo Q5_K | 775 ms | 12.31 tok/s | 5.96 s | 287.50 s |

The controls are the [pinned unmodified Unsloth fork](../../engine/models.json) at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a` and our existing build of that runtime. All three used the same Qwen3.5-4B Q4_K_M GGUF. Q4_K_M refers to the mixed-quantization file. Its recurrent input projection is Q5_K. Only the third server loaded the new Metal library. No arm used speculation.

* **Versus stock** the candidate won 31/48 pairs and 13/16 chat medians. Median time saved was 2.61% with a 95% bootstrap interval of 0.26–5.10%. Eight pairs cleared 10%. Only the Romeo and 1950s culture prompts were faster every time. The first-text medians give no evidence of an improvement.
* **Versus our existing build** it won 30/48 pairs and 12/16 chat medians. Median time saved was 3.83% with a 95% interval of 1.00–4.93%. The paired median decode gain was 4.38%.
* Every response reached the 64-token limit. All nine responses to each chat had matching text hashes. This establishes greedy output agreement on the measured requests.

These were the [previous study's](../solo/sources.json) eight questions and eight follow-ups from [OpenAssistant validation](https://huggingface.co/datasets/OpenAssistant/oasst1). They were separate from the kernel selection examples. The stock renderer produced the exact input IDs with reasoning off. The [runner](../../experiments/step_chat.sh) kept three servers resident on the same 32 GiB M4, sent one localhost request at a time, disabled prefix reuse and rotated all three positions on each chat. Context was 4,096. Each server received a separate warm-up. System swap remained around 10 GiB. This is a working laptop, without fixed clocks or isolation from background activity.

The [statistics](../../experiments/solo_stats.mjs) measure complete time through stream completion. For each pair, time saved is `100 × (1 − candidate time / control time)`. Take the median within each chat, then the median across chats. Decode uses tokens after the first divided by time from first streamed text to completion. The table pools those counts and times, whereas paired gains compare rates within each pair. The bootstrap resamples conversations 10,000 times, keeping the repeats together. Its interval describes this small set and excludes variation between machines.

[Timing rows](q4-requests.jsonl) · [Per-chat results](q4-summary.json)

## Eight held-out chats with a 128-token cap

![The two orders disagree on five of eight conversations](fresh.png)

The [public server test](../../experiments/step_fresh.sh) used four new English questions and four new follow-ups from the same [OpenAssistant validation split](fresh-sources.json). No message ID overlaps the 16-chat study. The stock renderer produced 22–363 input tokens per chat. I started stock and `./qwen serve --fresh --mojo-qkv`, checked the loaded libraries, warmed both and swapped which engine ran first for each chat. Both received the same token IDs, using the same 4,096-token context, temperature zero and no prompt reuse. I kept the public server's normal microbatch setting and used the stock default for its control.

| Engine | Median first text | Pooled decode | Median request | Sum of 16 replies |
|---|---:|---:|---:|---:|
| Stock llama.cpp | 736 ms | 11.10 tok/s | 11.87 s | 194.21 s |
| Mojo Q5_K | 781 ms | 11.20 tok/s | 11.91 s | 193.80 s |

The median across chats of the two-order average was **0.13% saved** (95% chat bootstrap interval −2.16% to +5.70%). The paired median decode gain was 0.72%. The candidate won 7/16 requests, four chat averages and both orders on just the variance question. No chat averaged 10% savings. The order-specific medians were +3.36% when stock went first and −2.66% when Mojo went first. With eight cases, small changes in run conditions can dominate the ranking.

All 16 pairs matched byte for byte. The friendship follow-up stopped at 97 tokens every time. The other seven chats reached 128 tokens and had median savings of 0.85%. The two suites differ in tasks, server count, microbatch settings and response lengths. These results do not isolate the effect of answer length.

[Timing rows](fresh-requests.jsonl) · [Per-chat results](fresh.json)

### Rechecking the largest loss

On the friendship follow-up the candidate took 13.77% and 20.26% longer in the two orders. The server reported 10.18 and 10.49 seconds in generation versus 8.56 and 8.77 seconds for stock. Prompt processing was quicker in one order and slower in the other.

A [third run with all three servers](friend-requests.jsonl) repeated only this chat. I used the 1,024-token microbatch setting of the first suite and rotated the order three times. The Q5_K candidate won 3/3 against stock and 2/3 against the previous build. Median elapsed times were 9.02 seconds for Mojo, 9.67 seconds for stock and 9.86 seconds for native. All nine answers matched the same 97-token reply. The slowdown did not reproduce. Changing the server count and microbatch setting prevents attributing the reversal to the kernel. This diagnostic stays separate from the eight-chat estimate.

## What actually helped

![Synchronized operator groups and independent Q5_K repeat](operators.png)

The [first profile](profile.json) split 64 ordinary decode positions across four older prompts. The recurrent input group, gate and controls, delta update and recurrent output accounted for 15.34%, 9.50%, 7.43% and 16.54% of synchronized time respectively. Timing boundaries include neighboring work such as normalization, convolution and residuals. They introduce waits and can change fusions. Those percentages cannot be compared directly with the [earlier, coarser trace](../solo/profile.json).

The [Mojo GPU kernel](../../experiments/step_air.mojo) consumes the original packed GGUF blocks. For each 256-value Q5_K block it joins four-bit values with the separate high bits using masks on 16-bit words. It reuses activation sums and inputs across two output rows. Each 16-lane group processes ten superblocks per row in five iterations. One 64-thread workgroup computes eight outputs. Across the 24 recurrent layers this touches 346,030,080 logical Q5_K weight bytes per ordinary token. No repack or second copy of the weights is required.

The [screen](screen.json) rotated three independent contexts for the same forced inputs. It compared single- and two-row tiles for five projections, one and four rows for the recurrent state update, and the previous fused FFN gate/up kernel. The new down and recurrent output kernels combine the matrix product and residual add. The pinned backend's existing MMA residual fusion starts at a larger batch size. The [shape and alias checks](../../experiments/step_select.inc) and ggml fusion table protect required intermediate results and unsupported inputs.

* The screen used 36 positions each from explanation and editing. The [confirmation](confirmation.json) used 36 positions each from extraction and configuration. Each discarded the first two decode positions per context. These tests timed several changes together, using separate boundaries for each group.
* The Q5_K recurrent input group saved 14.42% in the screen and 9.50% in confirmation. The delta update saved 4.94% and 2.18%. The Q4_K and Q6_K down projections lost 4.41% and 0.70% in confirmation. The recurrent output tied on wins at 36/72. Neither down projection, the output fusion, nor the experimental FFN and gate changes were selected for the CLI.
* The [isolated follow-up](isolate.json) changed only the Q5_K input projection. It reduced median input-group time from 17.47 to 15.22 ms across 96 pairs, winning 83. Median paired time saved was 14.02%, with 14.19% and 13.65% in the two orders. Dividing the logical weight bytes by those times gives 19.8 and 22.7 GB/s. This interval includes convolution and other operations. Actual DRAM traffic was not measured.

The measured share also puts the gain in perspective. Saving 14% on roughly 15% of the synchronized work would reduce that total by about two percentage points if all other work stayed fixed. This is a scale estimate. The end-to-end measurements above include different prompts and no synchronization probes.

## Why the CLI leaves the state update alone

The [numerical checks](parity.json) compared 272 complete 248,320-element logit vectors against the existing native runtime, including the prompt and 16 decode positions per case. Every greedy choice matched. Peak absolute difference was 0.00397 or less and maximum relative L2 error was 0.000204 or less. A separate trace counted all expected kernel launches. Instrumented timings are excluded from the chat results.

The [combined 512-token story](halt.json) changed course at absolute token position 259. With only [Q5_K](0002000/halt.json), the whole answer matched the reference hash. All 498 ordinary input tokens after shutdown matched, and all 24 recurrent projections used the kernel at each step, totaling 11,952 launches. The [state-only live run](0000010/halt.json) kept MTP active. It had no comparable solo tail.

For the [diagnostic rerun](margin.json), the test server stopped drafting after the first eight full verification passes in every arm. This kept inputs identical through position 258. The normal policy is unchanged. The runner checked all 248,320 scores at five positions and verified the winner against the following input token.

| After input 258 | Highest-scoring token ID | Difference from second place |
|---|---:|---:|
| Native control | 155025 | 0.00020218 |
| Q5_K only | 155025 | 0.00016403 |
| State update only | 155025 | 0.00045967 |
| Both | 169936 | 0.00000381 |

The same two tokens traded places on this Arabic story. The combined kernel's relative L2 error was 0.000057 at the flip. A small floating-point difference can change the entire subsequent answer. This rules out exact greedy parity for the combined path and motivates the single-kernel flag. The Q5_K path also changes floating-point order and has no universal bit-exact guarantee.

## Separate BF16 comparison against MAX

![Two orders for the 16 BF16 chats](max.png)

The installed MAX 26.7.0 [rejected Q4_K](../4b-conversation/max.txt). This comparison uses the existing native BF16 GGUF and MAX BF16 safetensors on the same Mac. Neither uses the new Q5_K kernel or MTP. MAX used the GPU overlap pipeline. Both engines received identical input IDs with prefix caching disabled. Each ran alone on blocks of eight chats. The [new measurement](bf-summary.json) reversed the starting engine for every chat in the [earlier block](../solo/bf-summary.json).

| Engine | Median first text | Pooled decode | Median request | Sum of 32 replies |
|---|---:|---:|---:|---:|
| MAX 26.7.0 | 1,330 ms | 4.44 tok/s | 15.57 s | 504.65 s |
| Native BF16 | 929 ms | 4.85 tok/s | 13.86 s | 446.91 s |

Native won 16/16 earlier and 15/16 in the repeat. The separate median savings were 9.95% and 8.85%. Averaging the two paired percentages for each chat before taking the median gives **10.34%** across chats (95% chat bootstrap interval 8.35–12.26%). Nine chats averaged at least 10%. When MAX started first the median saving was 10.84%, compared with 8.27% when native started first. The median across chats need not equal the average of two run medians.

All generations hit 64 tokens. Each engine was stable across its repeats, but only 16/32 cross-engine text hashes matched. On the eight chats with matching text in both orders, the median saving was 11.18%. There was no answer quality assessment. This is a BF16 comparison of these two installations. It cannot establish a 10% lead over stock llama.cpp.

[New timings](bf-requests.jsonl) · [Both orders](bf-repeat.json) · [Environment and builds](environment.txt) · [Reproduction](REPRODUCE.md) · [Checksums](sha256.txt)
