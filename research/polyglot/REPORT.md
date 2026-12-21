# Qwen3.5-4B on Apple M4 · Adaptive drafting in 16 languages

**Keep ordinary decoding as the default.** The new `--mtp-smart` option saved 4.1% against the previous compact MTP preset and 6.9% against stock MTP across the 32 new prompts. It took 0.9% longer than ordinary llama.cpp in the median pair. Plain llama.cpp delivered first text sooner on 27 of 32 requests. In the separate BF16 test we beat MAX for complete replies on 32/32, including all 14 text matches.

![Elapsed times, first text and pooled throughput](engines.png)

## What changed

- **Adaptive vocabulary.** The [Mojo selector](../../experiments/smart_mtp.mojo) keeps 49,152 fixed token rows including special tokens. Up to 16,384 more come from the prompt, then from the dominant script among the last 192 input tokens, then from the original shortlist. It recognizes eight broad script groups. It can refresh once if at least three of the first four generated tokens are missing. The [server](../../experiments/smart_mtp.inc) updates the private Q6_K draft matrix, row mapping and membership together between projections. It preserves the pinned backend's automatic fallback. The full target verifies all proposals.
- **Dynamic shutdown.** Three ordinary target steps after the prompt provide a reference time. At each block of eight four-position passes, the [Mojo rule](../../experiments/smart_mtp.mojo) divides total elapsed microseconds by eight plus the number of accepted guesses. If that exceeds 108% of the median single-step target time, it stops proposing tokens and stops mirroring the draft KV for this request. The reference excludes the draft cache update. The comparison includes drafting, verification and rollback. The margin is experimental. Discarding the incomplete cache on release prevents its reuse.
- **First text.** On fresh single-slot streaming requests, [the server](../../experiments/build_smart.mjs) can emit the target's first text before filling the draft cache and selecting its rows. It finishes setup before advancing generation. A 1,024-token microbatch accommodates the longer reports in one pass. Stock and fixed MTP used the existing default of 512. This experiment measures the combined configuration. It cannot attribute the entire difference to any one change.

## Head-to-head results

All six configurations produced 80 output tokens for each request. The 192 measured streams generated 15,360 tokens. Percentages below are median changes **within matched prompts**. Lower times and higher rates are better. The graph shows medians of absolute times and pooled decode rates. Ratios of separate engine medians need not match the paired results.

| New engine vs control | Time to first text | Decode rate | Whole request | Whole wins | First and decode both won | Whole time, 95% resampling range |
|---|---:|---:|---:|---:|---:|---:|
| Plain llama.cpp · Q4 | +8.5% | +2.1% | +0.9% | 15/32 | 4/32 | −2.4% to +4.9% |
| Stock MTP · Q4 | −0.6% | +9.9% | −6.9% | 19/32 | 12/32 | −11.8% to +3.0% |
| Our fixed MTP · Q4 | −1.3% | +3.8% | −4.1% | 20/32 | 10/32 | −10.6% to +0.9% |
| MAX · BF16 | −28.1% | +63.0% | −35.3% | 32/32 | 31/32 | −38.7% to −31.0% |

The Q4 comparisons use identical Q4_K_M target files. All four engines produced identical text on all 32 prompts. Across all requests, plain llama.cpp took **317.31 s**, the adaptive path **319.51 s**, stock MTP **333.03 s** and fixed MTP **335.60 s**. All three Q4 resampling ranges include zero. The first-text penalty against plain llama.cpp persisted across the resamples (+3.2% to +11.8%).

The stock baseline is the unmodified [pinned Unsloth llama.cpp fork](../../engine/models.json), revision `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. The project also relies on llama.cpp for the runtime and stock Metal target kernels. Each Q4 MTP path uses the same Q4_K_M draft sidecar with depth three. Fixed MTP refers to the existing compact vocabulary with full-head fallback and the Mojo KV update.

**MAX 26.7.0** ran with overlap scheduling, original BF16 safetensors and no draft model. The local MAX build [rejected Q4_K](../4b-conversation/max.txt), so the comparison used a separate GGUF BF16 target with a Q4_K_M draft head on our side. Our BF16 engine finished sooner in both orders (16/16 each), with pooled decode of 7.20 versus 4.52 tokens/s. First text arrived sooner on every conversation and 15/16 reports. The 14 identical replies included eight conversations and six reports. Those pairs saved 35.5% at the median. Different outputs on the other 18 can change acceptance and workload. This compares complete configurations at a fixed output budget. There is no answer-quality evaluation.

## Where it helped

![Time saved per prompt against each control](languages.png)

The strongest improvement over our previous engine was on **conversation**. We finished sooner on 14/16 chats and saved 9.1% at the median. On reports the new option won 6/16 and took 1.2% longer. Against plain llama.cpp the new option won 8/16 conversations and 7/16 reports. Chinese and Korean improved on both tasks. German and Italian lost on both. Two examples per language are too few to choose a language-based route.

First visible text on chats took a median 0.75 s with the new option, 0.85 s with our previous option and 0.70 s with plain llama.cpp. On reports the corresponding times were 5.27, 5.35 and 4.94 s. Against fixed MTP, paired changes were +1.6% on chats and −2.2% on reports. The startup experiment has not earned a default change.

![Vocabulary coverage, draft cost and target work](policy.png)

Full-vocabulary fallbacks fell from **30 to 5**. Some replies ended speculation before there was another chance to fall back. The adaptive shortlist covered the input tokens on all 32 requests. The median update cost was 24.4 ms. No first-four-token refresh was needed in this set. The new engine spent 0.27 s drafting per request versus 1.85 s previously. It made 2,124 target decode passes instead of 1,256, increasing median time in the target stage from 5.25 s to 6.45 s. The draft acceptance ratio hardly changed (34.5% to 34.9%), but far fewer proposals were attempted.

Shutdown fired on **29/32 Q4** replies, with 1,641 tokens generated afterward. On those 29 requests, the median of the initial reference times was 55.2 ms. The corresponding later single-step median was 83.8 ms. The early reference was lower in 25 cases. This can lead to a premature shutdown. Sequence position and GPU conditions also change as generation proceeds. On BF16, shutdown fired only once. The more expensive ordinary target made it easier for MTP to pay for itself on this setup.

## Second shutdown test

The initial timing samples often underestimated the cost of ordinary decoding. We built a second version that takes one ordinary sample after verification passes 2, 4 and 6. The decision still uses eight verification passes and the same 8% margin. We compared this schedule with the CLI's three upfront samples and plain llama.cpp on [12 additional synthetic conversations](followup-prompts.json) in 12 languages. Each had 65–118 input tokens and 80 generated tokens. All three paths produced identical text. Each possible order ran twice.

![Time saved per conversation with two shutdown schedules](followup.png)

| Q4 schedule vs plain llama.cpp | First text | Decode rate | Whole request | Whole wins | Shutdowns |
|---|---:|---:|---:|---:|---:|
| Upfront · CLI | +0.6% | +3.2% | +1.5% | 5/12 | 8/12 |
| Interleaved · experiment | +2.1% | +10.0% | −9.6% | 10/12 | 7/12 |

The median reference rose from 64.5 to 88.7 ms. Interleaving saved 4.5% against the CLI on the median pair, winning 9/12. The full set needed 632 target passes, down from 716. Total times were 93.18 s interleaved, 97.38 s upfront and 101.86 s plain. Against plain llama.cpp, the Japanese example took 31.0% longer and German took 14.0% longer. Two wins were under 1%. First text precedes the timing samples, so a difference there cannot be attributed to the schedule.

This [follow-up](followup.json) is a small Q4 conversation test. The second schedule has no report or BF16 measurements. Keep it experimental and repeat it across longer, varied replies. The main charts and the installed CLI use upfront samples.

## Correctness and protocol

- The [Mojo unit checks](../../experiments/smart_test.cpp) exercise partial UTF-8, script selection, duplicate and invalid IDs, row capacity and the 8% decision boundary. The [CLI checks](../../experiments/smart_cli.sh) exercise direct generation, incompatible modes, a one-token request and repeated independent requests on a live server.
- In a separate [cross-script check](refresh.json), English prompts requested Chinese, Russian, Hindi and Korean. We then repeated Chinese. All five 32-token replies matched ordinary decoding exactly. The [trace](refresh.log) shows that the generated prefix triggered a refresh on Hindi and both Chinese requests. Both Chinese replies still reached full-vocabulary fallback. Refresh can improve coverage without eliminating fallback.
- All three paths agreed on the [four older calibration prompts](check.json). A [separate state test](parity.json) pinned the switch to the first decision in two diagnostic runs. One continued mirroring the draft cache, while the other skipped it. Target logits and saved partial recurrent state were byte-identical one and twelve steps later. The unused draft position stayed at 86 while the control advanced to 97. The next fresh request also matched. This verifies a controlled transition. The full timed set compares generated text and step accounting without dumping state.
- The [frozen prompts](prompts.json) are synthetic. The 16 languages each have an everyday writing request (68–125 input tokens) and a numerical report (616–717). The paired prompts were excluded from kernel and decision-rule calibration. These are answer prefixes with a single observation per engine and prompt.
- The first MAX text-input block had [three tokenization mismatches](rejected.json). It was excluded in full. For the accepted runs all servers received the same [input IDs](inputs.json) produced by the pinned stock tokenizer. We [decoded those IDs with MAX's vocabulary](../../experiments/polyglot_ids.mjs) and verified exact UTF-8 bytes and all MAX-returned prompt IDs. This excludes the cost of rendering and tokenizing raw text.
- One active request at a time on a 32 GiB M4 MacBook Air. Temperature zero, thinking off, 4,096 context, fresh requests and unrelated warmup. Q4 used four resident processes and balanced order within each task type. BF16 used one resident server at a time and reversed the order after 16 requests. Times include loopback streaming from submission through stream completion. First text is the first nonempty text event. The decode proxy divides 79 tokens by remaining seconds. Stream chunking can shift that boundary.
- The Q4 run started with 12,603 MiB of system swap in use and ended with 11,618 MiB. Thermal state and background workload were uncontrolled. Native MTP runs included diagnostic markers. We resampled languages as 16 paired clusters 10,000 times. The ranges describe sensitivity to this language mix and omit run-to-run noise.

[Reproduction guide](REPRODUCE.md) · [Paired results](summary.json) · [All requests](requests.jsonl) · [Step timings](stages.json) · [Model hashes](../q6/models.txt) · [Environment](environment.txt) · [Checksums](sha256.txt)
