# v0.01 · Qwen3.5-4B on the Apple M4

**Our default Mojo worker finished sooner than Uzu on 26 of 30 chats using the same Mirai weights.** Median paired time saved was 8.17%. Eleven replies cleared 10%. Uzu delivered the first token earlier on its backend clock. We have a measurable advantage in total response time on this Mac. We still lack a consistent 10% lead.

[Open the portable report](Qwen-M4-v0.01.html) · [Plan](protocol.md) · [Reproduce](REPRODUCE.md) · [180 measurements](requests.csv) · [Literal answers](answers.json) · [Statistics](stats.json) · [Checksums](sha256.txt)

## Four engines, six configurations

One 32 GiB Apple M4, Low Power Mode on, one engine at a time. We reran [30 previously tested human prompts](../uzu-early/sources.json) in eight languages, 20–120 input tokens, this time with a fixed 128-token cap. The source is [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1). These are warm, single-request medians. The last column is a **separate** set of 12 short literal answers.

| Engine | Qwen3.5-4B weights | Decode tok/s | Backend TTFT | One-token HTTP | Full HTTP | At cap | Checks |
|---|---|---:|---:|---:|---:|---:|---:|
| Ours · Mojo | Mirai 4B-S | 17.65 | 269 ms | 249 ms | 7.56 s | 30/30 | 11/12 |
| Uzu 0.7.5 | Mirai 4B-S | 15.92 | 225 ms | 397 ms | 8.23 s | 30/30 | 11/12 |
| MLX-LM | 2-bit affine, group 64 | 21.35 | 416 ms | 315 ms | 6.29 s | 30/30 | 0/12 |
| MLX-LM | 4-bit affine, group 64 | 15.99 | 351 ms | 364 ms | 8.40 s | 30/30 | 12/12 |
| llama.cpp | Q2_K | 13.25 | 337 ms | 332 ms | 9.26 s | 16/30 | 5/12 |
| llama.cpp | Q4_K_M | 11.29 | 396 ms | 365 ms | 11.68 s | 30/30 | 12/12 |

Only the first two rows isolate the runtime on the same [Mirai 4B-S checkpoint](https://huggingface.co/trymirai/Qwen3.5-4B-S/blob/e7cb93ffb051446c1e5d540ba44dc77adb7537a6/README.md). Its original file uses QTIP-style trellis codes at roughly 2.5 bits per weight. Both engines ran the same [converted layout](../uzu/weights.sha256). [MLX-LM 0.32.2](probe-mlx.log) rejected the original configuration and [llama.cpp 963971fd8](probe-llama.log) expected GGUF. For the other rows we used the same base model family with native quantizations. The MLX files were converted locally from BF16 and Q2_K from BF16 GGUF. Q4_K_M was the existing [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF).

![Six configurations showing speed, latency, resident memory and checks](overview.png)

## Wins on complete requests

| Compared with our Mirai worker | Ours finished sooner | Median time saved | 95% interval by launch block |
|---|---:|---:|---:|
| Uzu, same weights | 26/30 | +8.17% | +2.48 to +9.98% |
| MLX 4-bit | 24/30 | +11.90% | +6.84 to +15.18% |
| llama.cpp Q4_K_M | 30/30 | +35.53% | +34.47 to +36.11% |
| MLX 2-bit | 1/30 | −18.27% | −22.53 to −11.53% |

The last three rows are exploratory comparisons of available setups, with different weights and outputs. All four comparators above completed all 128 tokens on every chat. Q2_K stopped early on 14. Its median full-length reply took 9.89 s over the remaining 16 questions. All 30 still count in the overview.

![Time saved by our worker across four setups](matchups.png)

The primary comparison computes 100 × (1 − ours / Uzu) within each question, then takes the median. It differs from the ratio of two unpaired medians. The 95% interval resampling questions was +3.34 to +10.60%. The six-block interval allows timing variation to cluster by launch. The median was positive in all six blocks. Only 11/30 individual requests saved 10%, below the [decision threshold](protocol.md).

The same-weight pair yielded 3,840 tokens each. Text matched byte for byte on 28/30, and all 30 after removing trailing whitespace. Rows 148 and 1140 differed only at the end. The stock API reports text and counts rather than token IDs. Previous [instrumented replay](../uzu-early/parity.jsonl) matched Uzu at all 744 snapshots for rounded logits, convolution history and recurrent state, with all 736 greedy decisions correct on those eight trajectories.

![Each question against Uzu in chronological blocks](paired.png)

## First-token latency and steady generation

Uzu's median backend first-token time was 225 ms, compared with 269 ms for our worker. Our separate one-token HTTP requests finished sooner on all 30 questions. The 249 ms HTTP median and 269 ms backend median come from **different requests**. The former uses a one-token cap, the latter measures the start of a long reply. Neither measures streamed display latency.

TTFT uses the Uzu rounded backend log, llama.cpp prompt time, or an in-process clock for the lab and MLX workers. Decode estimates use the number of output intervals divided by elapsed HTTP time after TTFT. They include delivery overhead. On matched questions our median rate gain over Uzu was 9.10%. The 90th percentile full-request latency was 8.61 s for us and 9.17 s for Uzu.

![First token and separate one-token probes](latency.png)

## Memory and answer quality

Our worker had a **47.24% smaller paired physical footprint** than Uzu. Median resident sizes were much closer, 2.89 GB versus 2.92 GB. The macOS counters account differently for file-backed and shared memory. For example llama.cpp Q4_K_M showed 0.31 GB physical footprint but 3.04 GB resident. Do not read the footprint difference as a 47% saving in total system RAM. The Node benchmark process is excluded. The measurements are after each reply, without peak-memory or energy claims.

![Two post-response process counters](memory.png)

The MLX 2-bit file was fastest and missed every literal check. Two of its 30 timed answers were empty after whitespace trimming despite reaching the token cap. This is a result for this specific locally converted file. Both 4-bit alternatives passed all 12 checks. Both Mirai runs returned “France” when asked for the capital of France. The [answer log](answers.json) shows every result. These probes cover a few facts, simple arithmetic and formatting. They do not measure overall quality.

![All 72 answer checks](checks.png)

## Where the project stands

* The Mirai path runs greedy text with packed Mojo GPU kernels on this M4. The combined history, prompt and output budget is 1,024 tokens. The CLI supports resident chat, history reuse and reset. The ordinary GGUF API and vision path use separate code.
* The [earlier 128–512-token trial](../uzu-early/README.md) recorded 17.69 tok/s, 248 ms TTFT and 9.33% median time saved against stock Uzu with the one-buffer default. That study did not record power mode. We keep those figures separate. The one-layer experiment stays opt-in.
* This is a research checkpoint. Launch the existing worker with `./qwen mirai --chat 64`. The evidence covers one M4 and this conversion. The next speed work should focus on GPU execution, keeping the whole-request and parity checks.

## Audit

The [36 successful launches](sessions.jsonl) lasted 29 minutes 20 seconds from first start to last exit, including a startup interruption. Each had one warm-up with an eight-token budget. We preserved [one failed Uzu startup](initial.log) and resumed before its warm-up. There was no overlap and no timed retry. The [scorer](score.mjs) checks launch order, process boundaries, full input IDs where exposed and prompt counts everywhere. All 432 [timed and diagnostic rows](measure.jsonl) remain available. [Backend logs](process.log), [binaries](binaries.sha256) and the [environment](versions.txt) identify the local setup.
