# Qwen3.5-4B on M4 · Editing and extraction

On three prompts that reuse input text, the Mojo draft mode completed the work **2.13–3.04× as fast** as the project's previous default in the median pair. It won all 12 comparisons with the previous default and all 12 with ordinary stock generation. Stock llama.cpp's own prompt lookup delivered most of this gain. The free-form explanation produced zero proposals and split the four comparisons with the previous default.

The clearest result specific to the Mojo algorithm was a **6.2% reduction in JavaScript edit time** against the built-in lookup in the same executable. The built-in algorithm won both other tasks in that comparison. Both modes are opt-in.

## Complete requests

Median seconds on four runs per setting. Each request ran to the model's end token. The input and output columns count tokens, including the template and stop token respectively.

| Task | Input / output | Stock | Previous default | Stock lookup | Mojo draft |
|---|---:|---:|---:|---:|---:|
| Fix a JavaScript slice bound | 132 / 88 | 10.36 | 10.01 | 4.23 | **4.06** |
| Change two YAML values | 141 / 89 | 11.50 | 9.57 | 5.19 | **4.38** |
| Extract a ticket description | 130 / 60 | 6.66 | 7.22 | 2.81 | **2.53** |
| Explain safe HTTP retries | 52 / 81 | 10.42 | 8.33 | 8.56 | 8.11 |

![Median and individual request times for all four tasks and settings](requests.png)

| Task | vs previous default | vs stock | vs stock lookup | Previous → Mojo decode tok/s |
|---|---:|---:|---:|---:|
| JavaScript | 2.37× · 4/4 | 2.48× · 4/4 | 1.10× · 3/4 | 10.0 → 29.4 |
| YAML | 2.13× · 4/4 | 2.44× · 4/4 | 1.25× · 3/4 | 10.6 → 30.1 |
| Extraction | 3.04× · 4/4 | 2.69× · 4/4 | 1.21× · 3/4 | 9.7 → 44.3 |
| Explanation | 1.03× · 2/4 | 1.29× · 3/4 | 1.05× · 4/4 | 10.4 → 10.6 |

Speedups are medians of comparison time divided by Mojo time within the same round. The first table takes medians independently. The machine showed substantial timing variation, including two previous-build requests above 20 seconds in the last round. All observations are included. The explanation is a control for timing noise since neither lookup produced a draft there.

All 64 requests matched the stock input IDs, generated IDs, text and stop reason for their task. The JavaScript result removed the erroneous subtraction, the YAML changed the port and log level, and the ticket field matched verbatim. These are four authored examples repeated for timing. The checks cover observed greedy outputs. They leave full-logit and recurrent-state parity under speculative batching untested. [Prompts](../../experiments/real_prompts.json) · [Raw responses](requests.jsonl) · [Per-pair ratios](summary.json)

## Isolating the Mojo algorithm

The first comparison used different executables. A second series held the executable and draft limits constant and switched the lookup algorithm. Each task ran three times per setting. A third configuration in this series used the previous project's opt-in `--prompt-lookup`, which matched four tokens and proposed up to eight. The new CLI uses a three-token minimum and a 16-token cap for both options.

| Task | Previous lookup | Built-in `--stock-lookup` | Mojo `--draft` | Paired change in time vs built-in | Mojo wins vs built-in |
|---|---:|---:|---:|---:|---:|
| JavaScript | 4.51 s | 4.75 s | 4.26 s | −6.2% | 3/3 |
| YAML | 5.36 s | 4.48 s | 5.37 s | +21.9% | 0/3 |
| Extraction | 3.60 s | 2.79 s | 3.21 s | +6.7% | 0/3 |

![Change in complete request time when switching from built-in lookup to Mojo within one binary](controls/paired.png)

All 27 additional requests matched the first series' stock outputs. Mojo offered fewer speculative tokens on every task. For instance, it proposed 52 tokens for the ticket and all 52 were accepted. The built-in algorithm proposed 64 and accepted the same 52. This second series reversed the apparent YAML and extraction advantage over stock lookup in the first series. [Control observations](controls/requests.jsonl) · [Matched comparisons](controls/summary.json) · [Control hashes](controls/sha256.txt)

## Where the slower runs spent time

The control data let us split the difference into reading the prompt and producing the answer. The table sums the three same-executable pairs per task. Positive seconds mean Mojo took longer. HTTP time also includes request overhead.

| Task | Extra prompt time | Extra generation time | Extra HTTP time |
|---|---:|---:|---:|
| JavaScript | +0.273 s | −1.176 s | −0.901 s |
| YAML | +2.374 s | +0.827 s | +3.214 s |
| Extraction | +0.449 s | +0.778 s | +1.228 s |

**74% of the aggregate YAML gap occurred before the first lookup.** Both paths use the same prefill code. These runs cannot isolate the cause of that variation. An additional diagnostic run showed two extra target-model steps on YAML with Mojo, a cost worth measuring independently. For extraction, the diagnostic saw one fewer step and faster generation with Mojo (1.215 vs 1.389 s), reversing the control result. The cause of that loss remains uncertain.

To measure the search cost directly, the [Mojo replay](../../experiments/draft_replay.mojo) links the same optimized object as the native build. It reconstructs each lookup from saved greedy IDs, checks proposal and acceptance counts against the server, and times the full CPU sequence including matching the proposals to saved answers. Each value is the median of five process means with 500 warmups and 20,000 iterations each. The pinned Mojo 1.2 compiler emitted a standalone ARM64 routine with no calls out to other functions. [Mojo Bencher](https://mojolang.org/docs/std/benchmark/bencher/Bencher/) · [Timing API](https://mojolang.org/docs/std/time/time/) · [Raw replay times](controls/replay.txt)

| Task | Mojo lookup calls | CPU replay per answer | Target steps, built-in → Mojo | Checkpoint restores, built-in → Mojo |
|---|---:|---:|---:|---:|
| JavaScript | 9 | 1.06 µs | 13 → 12 | 4 → 3 |
| YAML | 13 | 1.88 µs | 14 → 16 | 4 → 3 |
| Extraction | 7 | 0.67 µs | 8 → 7 | 1 → 0 |
| Explanation | 80 | 4.57 µs | 80 → 80 | 0 → 0 |

The last two columns come from eight separate server requests with `--perf -lv 5`. All eight returned the original stock token IDs. Target steps count single-token submissions and speculative verification submissions, including checkpoint replays. With this hybrid model a rejected proposal can trigger restoration of a 52,691,548-byte checkpoint and another model pass. The live server's cumulative draft timer for all four tasks measured 0.239 ms for Mojo and 0.221 ms for built-in lookup, including dispatch around the routine. That overhead is far smaller than the observed request differences. [Filtered server trace in JavaScript, YAML, extraction and explanation order](controls/verification.log)

## What took the time

On the previous default, generating the answer accounted for 85–92% of request time across the four task medians. A diagnostic replay of the JavaScript prompt timed 16 single-token steps after warmup. The feed-forward layers were the largest group. Their quantized matrix operands accounted for 1.37 GB of the 2.73 GB visited by matrix multiplies per step. These are logical tensor sizes. Actual memory traffic depends on caching.

| Group | Calls per token | Time per token | Share of measured group time |
|---|---:|---:|---:|
| Feed-forward layers | 32 | 46.0 ms | 45.6% |
| Recurrent attention blocks | 24 | 36.5 ms | 36.2% |
| Output projection and final normalization | 1 | 9.6 ms | 9.5% |
| Full attention blocks | 8 | 8.8 ms | 8.7% |

The callback synchronizes Metal at each block's attention residual, layer output and the final logits. It includes adjacent normalization and residual work in the groups. Running the same 16 steps took 1.85 s normally and 1.63 s with the extra boundaries. Treat the shares as approximate. Both replays checked greedy decisions against the saved stock tokens. The request tables use ordinary execution. [Profile](profile.json) · [Diagnostic source](../../experiments/metal_profile.cpp)

The [Mojo routine](../../engine/draft.mojo) reduces the number of serial passes through those layers. It searches prior tokens for the longest suffix match up to 32 tokens, preferring the most recent tie. Three matching tokens permit up to four proposals. Longer matches permit up to 16. The pinned backend runs the 4B model over the proposals together and handles verification and rollback. The Metal matrix kernels are shared. Use this mode when the answer is likely to retain substantial input text.

## Setup and reproduction

Apple M4, 32 GiB, full Metal offload, four CPU threads, flash attention, one slot, 4,096-token context. The local Q4_K_M file matches the [pinned 4B GGUF](../../engine/models.json). Stock is the unmodified Unsloth llama.cpp distribution at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. The previous default uses the existing project build without lookup. Stock lookup and Mojo use a three-token minimum and a 16-token maximum. [Host](host.txt) · [Binary and model hashes](sha256.txt)

Each round rotates server order and prompt order. One server runs at a time with an unrelated warmup. The client applies the model's chat template with thinking disabled and tokenizes it before timing. The timed interval is the complete local HTTP completion over a Unix socket, including the reply transfer. All runs have zero reused prompt tokens, greedy sampling and a 160-token cap. Loading the model and starting a one-shot CLI add time.

The public CLI answered 42 on Metal and CPU, obeyed a one-token cap, handled interactive chat, and returned the stock JavaScript fix through `run --draft`. The `run --stock-lookup` command reproduced the ticket extraction. A separate `serve --draft` test returned the same fix through `/v1/chat/completions`, accepted 76 of 104 proposals, and answered a subsequent arithmetic request. The test server was stopped. [Server result](server.json)

With the [Mac prerequisites](../../README.md#build-and-reproduce-on-the-mac), local checkpoint, curl and jq, use fresh output paths. The first build prepares the reference and prior engine. The second builds the isolated native CLI and server.

```sh
WITH_REFERENCE=1 ./engine/build.sh
./engine/build.sh --native
bash experiments/real_prompts.sh .cache/real-prompts
bash experiments/real_prompts.sh .cache/lookup-controls --lookup
c++ -std=c++17 -O2 -I.cache/llama-src/include -I.cache/llama-src/ggml/include \
  -I.cache/llama-src/vendor/nlohmann experiments/metal_profile.cpp \
  -L.cache/build/bin -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/build/bin" \
  -o .cache/obj/metal-profile
head -1 .cache/real-prompts/requests.jsonl | .cache/obj/metal-profile .cache/models/Qwen3.5-4B-Q4_K_M.gguf
```

Replay the lookup timing without loading the model. The columns are task, calls, proposed tokens, accepted tokens, mean Bencher nanoseconds and mean wall-clock nanoseconds per full answer. Run the final pipeline five times for the published protocol.

```sh
.cache/mojo/bin/mojo build -O3 --emit asm engine/draft.mojo -o .cache/native/draft.s
.cache/mojo/bin/mojo build -O3 experiments/draft_replay.mojo -Xlinker .cache/native/obj/draft.o -o .cache/native/draft-replay
jq -r 'select(.round==1 and .arm=="mojo") | [.task, (.prompt|length), (.timings.draft_n//0), (.timings.draft_n_accepted//0)] + .prompt + .tokens | @tsv' results/4b-draft/requests.jsonl |
  xargs -L 1 .cache/native/draft-replay
```
