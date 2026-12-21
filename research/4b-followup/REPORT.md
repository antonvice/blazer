# Qwen3.5-4B on M4 · Draft verification and feed-forward kernels

The revised `./qwen run --draft` and `./qwen serve --draft` won 23 of 24 complete requests against built-in lookup and 22 of 24 against the previous Mojo draft. All 72 requests had identical greedy outputs within each task. Use this for copying or editing text. The experimental GPU kernels stayed out of the engine.

![All six paired observations per task and the separate kernel measurements](measurements.png)

## Complete requests

The three time columns show median seconds from the client. Percentages are medians of six within-round changes, so they can differ from the ratio of the displayed medians. Negative means less time.

| Prompt | Input / output tokens | Built-in lookup | Previous Mojo | Revised Mojo | vs built-in | vs previous |
|---|---:|---:|---:|---:|---:|---:|
| YAML edit | 141 / 89 | 4.23 | 3.89 | 3.49 | −17.7% | −9.4% |
| Ticket extraction | 130 / 60 | 2.64 | 2.62 | 2.15 | −21.0% | −10.4% |
| New backup YAML | 105 / 56 | 3.99 | 3.69 | 2.86 | −27.2% | −24.7% |
| New incident extraction | 91 / 34 | 1.94 | 2.26 | 1.84 | −11.7% | −19.7% |

The [previous three pairs](../4b-draft/REPORT.md#where-the-slower-runs-spent-time) showed a 21.9% YAML loss and a 6.7% extraction loss. With alternating warm servers, even the unchanged previous algorithm was 8.7% and 7.4% quicker than built-in lookup in the median pair. Both losses reversed. In the previous YAML test, 74% of the aggregate gap occurred before drafting began. These runs cannot identify the cause of that prompt-time variation.

The [new Mojo policy](../../engine/bounded_draft.mojo) allows up to 12 proposals after a three-token match, up from four. A longer match still permits 16. It stops copying before the loaded vocabulary's EOS or EOT. After a long uninterrupted line it also stops before a standalone newline, a heuristic for field extraction. The model still decides the next token. Qwen uses different EOS and EOT IDs. A pilot checking EOT alone missed the user message ending and was excluded.

* **YAML** went from 73 accepted proposals out of 96 to 75 out of 93. In a separate trace, generation passes fell from 16 to 13 and checkpoint restores fell from three to two. Built-in lookup took 14 passes. Median paired generation time fell 12.6% against the old Mojo draft.
* **Extraction** accepted all 52 proposals in both Mojo versions. The group sizes changed from 4, 16, 16, 16 to 12, 16, 16, 8. Both used seven passes and zero restores. Revised generation was 11.6% quicker in the median pair. Timing alone cannot isolate a batch-size effect. Against built-in lookup, a median 160 ms prompt-time advantage also contributed to the win.
* **Original writing** produced no proposals on the HTTP explanation, with 80 generation passes in all three traces. The earlier Mojo CPU replay measured 1.88 microseconds for the entire YAML search. Eliminating that cost with ARM assembly would save less than 0.001% of this request.

The second YAML and incident prompts were held out of the proposal design. Four prompts cannot establish general performance. The [public server check](draft/public.jsonl) reproduced the original stock answers, including JavaScript and the explanation. The one-shot CLI reproduced the YAML. These are greedy text and token checks. Full logits and recurrent state were not compared in this series.

## Protocol and evidence

Apple M4, 32 GiB, Q4_K_M, full Metal offload, 4,096-token context, one slot, four CPU threads, flash attention, temperature zero, thinking off and a 160-token cap. Pinned llama.cpp revision `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. Three servers ran the same executable and stayed loaded, each warmed with a JavaScript edit. Only one request ran at a time. All six server orders ran for every task. Each request started with zero cached tokens. HTTP timing includes generation and reply transfer over a Unix socket. Formatting, tokenization and loading were outside this timer.

[Prompts](draft/prompts.json) · [72 requests](draft/requests.jsonl) · [Paired ratios and phase timings](draft/summary.json) · [Trial hashes](draft/sha256.txt) · [Verification trace](draft/verification.log) · [Old traces](../4b-draft/controls/verification.log)

The trial used an isolated build under `.cache/bounded`. The native build compiled identical Mojo objects. To count generation passes, count the `max possible draft` lines per request, including checkpoint replays. Trace order was JavaScript, YAML, ticket, backup, incident and HTTP explanation.

## Metal feed-forward experiment

The stock model supplied the layer-zero input for the first decode token of the HTTP explanation, both 2,560 × 9,216 Q4_K weight matrices and the 9,216 SwiGLU outputs. The capture also checked the first two greedy choices against stock. Each candidate fused gate, up and SwiGLU. The down projection and other layers were outside this test.

| Candidate | Stock graph | Fused | Paired time change | Wins | Relative L2 error |
|---|---:|---:|---:|---:|---:|
| Direct Q4_K Metal | 657 µs | 763 µs | +18.1% | 0/6 | 2.73 × 10⁻⁷ |
| Mojo packing + Metal | 525 µs | 540 µs | +1.9% | 2/6 | 2.52 × 10⁻⁷ |

Six launches per layout, each with 12 warmups and 80 alternating pairs. Each operation waited for completion. Timings include submission and synchronization. Stock used the unmodified ggml Metal graph. Candidates used direct Metal command buffers. Reference times differ across launches, so compare each candidate with its own paired reference. Weights were resident. Packing expanded the weights from 26,542,080 to 29,491,200 bytes and took 5.6 ms including buffer preparation. The conversion and thread mapping both changed. Both candidates passed the relative L2 threshold of 0.0001. Neither consistently beat stock.

The [Mojo GPU entry point](../../experiments/ffn_gpu.mojo) shares its [per-lane arithmetic](../../experiments/ffn_lane.mojo) with a CPU check. That check covered all 9,216 values at 2.79 × 10⁻⁷ relative L2 error. The installed Mojo 1.2 compiler recognized the M4 target but [could not import max.gpu](metal/air.log). The direct Mojo GPU code remains uncompiled and unverified. The measured GPU programs used Metal Shading Language.

[Capture](metal/capture.json) · [Data hashes](metal/sha256.txt) · [Kernel timings](metal/observations.jsonl) · [Summary](metal/summary.json) · [Mojo CPU check](metal/mojo-cpu.txt)

## Modular MAX Serve

The [comparison driver](../../experiments/compare_max.sh) runs ordinary stock llama.cpp, the native Mojo draft and [Modular MAX Serve](https://max.modular.com/stable/cli/serve/) through local OpenAI completions. It renders non-thinking prompts once, checks the rendered tokens against saved stock IDs, then sends the same text to each engine. MAX uses one GPU, batch size one and prefix caching off. Model files must be local. The driver records generated text, usage, parity, available token IDs and wall time. Each engine runs separately in fixed order, with less control over drift than the paired lookup test.

The [one-round smoke test](comparison/summary.json) matched all eight stock and Mojo answers and prompt lengths. [MAX was unavailable](comparison/max-status.json) because its executable was missing. No MAX throughput result or support for this exact GGUF has been established. Report different precision, tokenization or answers separately.

## Reproduce

Start from the [Mac build instructions](../../README.md#build-and-reproduce-on-the-mac) with stock, Mojo and the local pinned 4B GGUF available. Pick fresh directories.

```sh
./engine/build.sh --native
bash experiments/paired_draft.sh .cache/draft-repeat
bash experiments/ffn_metal.sh .cache/metal-repeat
.cache/mojo/bin/mojo run experiments/ffn_lane.mojo .cache/ffn4
bash experiments/compare_max.sh .cache/comparison-repeat 3
```

The comparison looks for `.cache/max/bin/max` or `max` on PATH and `.cache/models/max-Qwen3.5-4B`. Override with `MAX_BIN` and `MAX_MODEL`. Set `MAX_WEIGHTS` to an absolute local GGUF path to probe it against local model metadata. Check `max-status.json` and the server log before interpreting measurements. With a compatible MAX GPU toolchain, the direct kernel check is `mojo run --target-accelerator apple-m4 experiments/ffn_gpu.mojo .cache/ffn4`.
