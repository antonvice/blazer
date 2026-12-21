# Qwen3.5-4B on M4 · Prompt processing and deeper MTP

**Depth three helped generation across both experiments. First text still generally arrived later.** For fresh greedy Q4_K_M conversation on this Mac, try the following. Ordinary generation stays the default. Selecting compact MTP without a width still requests one draft token.

```sh
./qwen run --fresh --mtp-compact --mtp-tokens 3 --tokens 64 "Why do clouds float?"
./qwen serve --fresh --mtp-compact --mtp-tokens 3 --port 8080
```

Omit `--fresh` to retain the server's prompt reuse for ongoing chats. The tested preset requires the pinned 4B target, Metal, the matching Q4_K_M draft model and the existing compact overlay. The new prefill kernels are research builds. [Setup and reproduction](REPRODUCE.md) · [Request records](requests.jsonl) · [Paired comparisons](summary.json) · [Stage timings](stages.json)

## Can we win both?

The same depth-three and tuned stock servers participated in two four-server experiments. Across their 64 matched pairs, first text took **3.14% longer**, decode was **26.95% faster** and full requests took **15.61% less time**. Depth three won 24/64 on first text, 56/64 on decode, 52/64 on total time and **23/64 on both first text and decode**. All 64 answer prefixes matched stock exactly.

This is eight prompts with eight repetitions per prompt. Dropping each prompt in turn left a 23.1–30.2% median decode increase, 13.4–17.5% total time saving and 2.1–5.1% first-text penalty. That checks sensitivity to prompt choice within this sample. It does not establish what a different workload will do. The direct medians were 546 vs 613 ms to first text and 10.50 vs 13.29 tokens/s, stock then depth three. Percentages are medians of within-pair changes, so dividing the separate medians gives different numbers.

## Draft depth

The initial comparison rotated stock and three compact MTP configurations. The target always checks the full vocabulary. Depth is the maximum number of proposals from repeated use of the same trained one-block head. A depth-three verification can process four positions in one target call. The last call may be shorter.

| vs tuned stock · 32 pairs each | First text | Decode rate | Full time | Decode wins | Won both |
|---|---:|---:|---:|---:|---:|
| One proposal | +4.79% | +15.50% | −8.19% | 25/32 | 7/32 |
| Two proposals | +4.03% | +28.15% | −14.69% | 26/32 | 11/32 |
| Three proposals | +5.80% | +28.46% | −15.56% | 29/32 | 9/32 |

![Changes in time to first text, generation rate and total time](depth.png)

| Depth | Accepted / proposed | Target passes after prefill | Draft time per reply | Target time per reply |
|---|---:|---:|---:|---:|
| 1 | 336 / 504 | 528 | 173 ms | 2,125 ms |
| 2 | 440 / 804 | 424 | 267 ms | 1,754 ms |
| 3 | 472 / 1,092 | 392 | 359 ms | 1,629 ms |

Counts are totals. Times are medians of per-request stage sums. All arms produced 864 tokens after their first tokens. With depth three, 392 target calls plus 472 accepted drafts account for all 864. Of the 352 third positions proposed, only 72 were accepted. Depth three saved 7.69% of total time directly against depth one. Against depth two the saving narrowed to 1.21% with 19/32 wins. Depth two is a reasonable choice when limiting draft work.

On a separate set of rotations with the two kernel experiments resident, the unchanged depth-three control improved decode by 23.70% and saved 15.61% of total time versus stock. The corresponding first-text time was 1.55% higher. This repeat is already included in the 64-pair headline.

## What happened outside the main study?

I ran the **public** `./qwen serve --fresh --mtp-compact --mtp-tokens 3` command against tuned stock, with no internal timing instrumentation. These were different prompts with two orders and 32-token answers. All eight pairs produced identical text. First text came 13.47% sooner in the median pair, but decode fell 2.89%, total time rose 3.26% and only **2/8** won on both metrics.

| New prompt | Decode change | Total time change | Draft behavior |
|---|---:|---:|---|
| Apartment move | +17.6% | −16.1% | Kept shortlist |
| Piano practice | +26.5% | −14.3% | Kept shortlist |
| Airport story | −18.4% | +18.2% | Full head after 2 of 16 generated tokens outside subset |
| Tree colors in Chinese | −31.2% | +32.0% | Full head from the start, 29 of 43 prompt tokens outside subset |

The airport story accepted 10 of 60 proposals per reply. The Chinese answer accepted 13 of 48. Those observations make draft coverage worth checking, but two repeats and one prompt in Chinese cannot establish a language effect.

![Paired improvements by task including the uninstrumented public CLI](workloads.png)

The separate [CLI and server regression run](cli.json) checked 18 replies across ordinary generation, the three compact depths and reuse. The 617-token prompt split into 512 and 105. On the repeated cached request, the server reused 93/97 prompt tokens and gave the same answer. Both flag orders worked for the deeper settings. The CLI rejects depth zero and compact depths above three.

### Does forcing the shortlist recover the losses?

I replayed the same four public prompts in two orders with depth three on both servers. One used automatic fallback, the other set `LLAMA_MTP_DRAFT_FALLBACK=0`. All eight text pairs matched. Forcing the shortlist won four of eight on decode and four of eight on total time. Paired medians were +0.35% decode and +0.14% total time.

On the Chinese prompt the restriction cut acceptance from 13/48 to 7/68 each time, which forced six more target passes. Median paired decode fell 10.0%. The story stayed at 10/60 either way. Its total time improved in one order and regressed in the other. Moving and piano also retained the same counts. Swap in use reached 10.65 GB in this separate block. The best evidence here is the repeatable change in proposals. The timing results give little reason to disable fallback.

## Where the prompt time went

[Two synchronized profiles per length](profile.json) show that gate, up, activation, down and the residual together account for 51.1% at 48 tokens, 52.6% at 112 and 54.8% at 512. The recurrent update group accounts for about 13% at each length. It includes work since the preceding boundary, including query and key normalization. Splitting the graph changes fusion and synchronization. Use these measurements to choose targets. Use the streamed requests below to judge speed.

![Stock profile and isolated operator comparisons](profile.png)

### What ran on the GPU

The [Mojo source](../../experiments/prompt_air.mojo) compiles to Apple AIR. The [isolated Metal backend](../../experiments/build_prompt.mjs) binds the compiled functions to the same ggml command encoder. The host checks shape, data type, strides and state handling in the [dispatch code](../../experiments/prompt_dispatch.inc). All verification batches stay on the existing kernels. The experiment covers prefill batches of 32–512 positions on the pinned 4B model.

* **Recurrent update and SwiGLU.** One SIMD group holds one, two or four adjacent state rows and shares key, query and gate loads. It replays pending draft inputs before consuming the prompt, writes token outputs and writes the final recurrent state. The server experiment used the two-row version and a four-wide SwiGLU kernel. The [operator screen](ops.json) measured all three row counts and two activation widths. The two-row version was slower at all three timed sizes. Four rows came closest to stock at 48 tokens. The activation results depended on shape.
* **FFN weight cache.** The Mojo unpacker converts each named Q4_K gate and up matrix once to the half-precision values used by the stock M4 matrix shader. The native half-precision matrix kernel then uses the cached buffers for prefill. Decode still reads the quantized matrices. This opt-in cache is process-local to a serial single-model benchmark. It holds 64 × 47,185,920 bytes = **2.81 GiB** of extra weight buffers for the MTP server, excluding allocator overhead. The isolated gate multiplication matched stock exactly and saved 7.1%, 35.2% and 11.7% at the three lengths. That experiment reuses a single matrix. The full model cycles through all layers.
* **Startup cost.** The [excluded warm-up requests](dispatch.json) also show the cost of initial setup. First text with cached matrices took 1.61 and 1.63 seconds in the two blocks, against 0.57 and 0.55 seconds for depth three alone. This is the first request after server load and includes other initialization. It does not isolate unpacking.

### Whole requests decide

| Change relative to depth three with stock prompt kernels | First text | First wins | Full time | Full wins |
|---|---:|---:|---:|---:|
| Recurrent update and activation | −3.80% | 18/32 | −1.43% | 17/32 |
| Cached gate and up matrices | +4.11% | 14/32 | +2.74% | 10/32 |

The recurrent and activation variant won 9/16 first-text comparisons in each set. Directly against stock llama.cpp, first text took 9.70% longer for this variant and 9.23% longer with expanded weights. The control in the same experiment was 1.55% later than stock. These paired medians are not additive. Variability was large enough for the direct comparison against the control and the separate comparisons against stock to rank differently. Neither kernel experiment qualified for the CLI.

![First text and full requests for both changes](first.png)

### Numerical checks

* [Operator tests](ops.json) cover 31, 32, 48, 112 and 512 tokens. The tests prefill output memory with nonfinite values, verify all outputs including the state, exercise two to four pending inputs and check that the stock path handles short batches and retained snapshots. Peak absolute error was at most 1.20 × 10⁻⁷ on those tensors. The 324 timed graphs cover 12 rotations at 48, 112 and 512 with matching stock controls.
* [Full-model profile](profile.json) compares the combined experimental path against stock, including two ordinary and two instrumented passes per length. All 12 comparisons of 248,320 final logits agreed on the greedy choice. Worst relative L2 error was 0.0755% or less and peak absolute difference was 0.01159. The 512-token input is a document excerpt. These next-token checks leave long-generation parity unverified.
* [Server traces](dispatch.json) show 24 recurrent and 32 activation dispatches per prompt in the first variant and 64 cached projections in the other. All 64 replies from those two variants matched their depth-three controls in output text and the sequence of proposal lengths and accept counts. The target still sees the full vocabulary. These are greedy tests.

## BF16 targets including Modular MAX

I tested four conversations from the second set with a 24-token answer budget in both engine orders. The installed MAX 26.7.0 build [rejected Q4_K](../4b-conversation/max.txt). MAX used the [original Qwen3.5-4B BF16 shards](../4b-conversation/source-sha256.txt), GPU 0, overlap scheduling and prefix caching off. Stock and our native build used the BF16 GGUF conversion of that checkpoint, which retains some tensors in F32. **Only the last row adds a Q4_K_M draft model** and the compact shortlist. The target remains BF16. The experimental prompt kernels were off.

| Median of eight runs per engine | First visible text | Decode rate | Complete | Text matches vs stock |
|---|---:|---:|---:|---:|
| Stock llama.cpp | 939 ms | 3.84 tok/s | 7.20 s | 8/8 |
| Modular MAX | 1,290 ms | 3.97 tok/s | 7.19 s | 4/8 |
| Native Mojo graph | **664 ms** | 4.13 tok/s | 6.37 s | 8/8 |
| Native graph + depth-three MTP | 961 ms | **6.27 tok/s** | **5.23 s** | 8/8 |

Depth three finished sooner than MAX in 8/8 comparisons. Its paired median was 27.27% less time, 54.09% higher decode rate and 20.85% less time to first text. It won both first text and decode in 5/8. Against the plain native graph, adding speculation saved 17.84% of total time but increased first-text time by 37.96% in the median pair. The plain graph had the lowest median time to first text.

Each engine ran separately in the order stock → MAX → native → native MTP and then in reverse. The stock median shifted from 8.63 to 5.74 seconds. The first-text comparison of native MTP against stock swung from 28.55% sooner to 59.64% later. MAX reproduced all input IDs. Its text diverged on gardening and train planning in both blocks. Those variations, different outputs and the extra draft model limit what we can infer. This is a local system comparison over four prompts. [Raw BF16 records and per-order results](bf16.json)

![BF16 target comparison with markers for each run order](engines.png)

## Method and scope

* Apple M4, 32 GiB unified memory, macOS 26.6.2. Native Metal and local loopback. [Pinned unmodified Unsloth llama.cpp fork](https://github.com/unslothai/llama.cpp/tree/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a) for stock. The project uses a Mojo decoder graph with llama.cpp tensor storage, Metal execution, tokenizer and server. Compact MTP adds the Mojo cache graph and the Metal draft shortlist. The underlying draft and verification loop comes from the pinned backend.
* Greedy streaming completions, thinking disabled, one active request, context 4,096. All llama.cpp-based measurements use Metal, flash attention, four CPU threads, no context checkpoints and no prompt reuse. Warm up each server with eight output tokens. Each measurement begins at the client request and ends at stream completion. First text is the first nonempty stream chunk, which can contain multiple tokens. Decode rate divides the remaining token count by elapsed time after that chunk. A fixed answer budget measures a prefix and says nothing about final answer quality.
* [Q4 inputs](inputs.json) range from 44 to 112 tokens for the main sets. Original chats have 24 generated tokens and the second set has 32. Each main block has four resident servers with each arm appearing once per order position per prompt. The MTP servers include stage logging. The candidate builds additionally log prompt dispatches. The stock server is uninstrumented. The two-server public CLI test does not log stages. System swap in use was roughly 8.8–9.2 GB during the main Q4 timings. Other work on the machine can change clock speed and memory pressure.
* Compare each task against its control in the same round and experiment. Taking the median of paired ratios differs from comparing medians for each server. No trimming of slow observations. A joint win requires strictly earlier visible text **and** higher decode rate on that pair. For a default change we looked for matched text, at least 14/16 joint wins and a favorable median on both metrics for every prompt in each main set. No candidate met that criterion.

[Model fingerprints from the previous run](../q6/models.txt) · [Source and artifact checksums](sha256.txt)
