# Blazer · Mac inference roadmap

## Qwen3.5 · multi-token prediction

The native CLI can select a trained MTP head in a full GGUF or a matching separate draft GGUF. The pinned 4B Q4_K_M requires a separate head. Prompt lookup and MTP are mutually exclusive. [All three initial 4B MTP configurations](research/4b-conversation/REPORT.md#mtp) matched the greedy answers and lost time on everyday prompts. Keep ordinary generation as the default.

The [M4 profile](research/m4-study/REPORT.md) attributed 84.6% of measured MTP decode time to the target pass. [GPU sampling and asynchronous token feedback](research/pipeline/REPORT.md) have separate tests. The [Mojo kernel now runs inside the Metal encoder](research/inline/REPORT.md), with numerical checks after acceptance and rejection. Verification time changed by less than 1% in either direction across the two prompt sets.

The [MTP prompt and memory study](research/traffic/REPORT.md) tests skipping checkpoints for fresh requests, restricting the draft vocabulary on Metal and updating the draft cache with a Mojo graph. Full verification still uses 2.73 GB of quantized matrices per pair. The [two-position Q6_K experiment](research/q6/REPORT.md) found that stock already reuses weights across both positions. The fastest Mojo variant from the screen lost its independent check. Keep the stock projection.

The [prompt and draft-depth study](research/prompt/REPORT.md) measured the target prompt pass at 48, 112 and 512 tokens. The FFN accounted for 51–55% of the synchronized profiles. The compact CLI now accepts up to three draft tokens. Keep ordinary generation and the original prompt kernels as defaults.

The [fused Q4_K and adaptive MTP study](research/adaptive/REPORT.md) tests four Mojo SIMD-group tiles on packed gate and up weights. All four were slower than stock. Adaptive MTP needed 15 more target passes than fixed depth three across 36 fresh replies. Keep the new policy opt-in and stock prompt kernels enabled.

The [sustained decoding study](research/sustained/REPORT.md) tests shared-memory Mojo tiles and a confidence and timing policy against fixed depth three and ordinary llama.cpp on 128, 256 and 512 tokens. Keep both experiments opt-in. Before automating routing, repeat on a quiet Mac with more distinct prompts and separate results for the compact and full draft vocabularies.

The [four-position verification study](research/verify30/REPORT.md) found that the existing compact MTP path finished sooner than plain llama.cpp on 21 of 23 requests that stayed compact and only one of seven that switched to the full draft vocabulary. The groups had different tasks.

The [16-language study](research/polyglot/REPORT.md) adds adaptive vocabulary selection, cost-based shutdown and earlier streaming through `--mtp-smart`. On Q4, full-head fallbacks fell from 30 to 5 in 32 requests. Early shutdown also reduced the opportunities for fallback. The new option took 0.9% longer than plain llama.cpp at the median and delivered first text sooner in only 5/32 cases. Keep ordinary decoding and the stock target kernels as defaults.

The [50-prompt test](research/long50/REPORT.md) found no consistent advantage from interleaving the timing samples. The revised path beat plain llama.cpp in 25/50 pairs and the installed policy in 26/50. Direct activation writes and skipping unused rollback data passed the state checks. The first-text improvement shrank to 0.74% across 24 confirmation pairs and changed direction with order. Keep these changes experimental.

The [ordinary decode profile](research/solo/REPORT.md) matched 498 consecutive positions after MTP stopped. Both observed shutdowns in the replay diagnostic consumed pending inputs on the first ordinary step only. The new Mojo gate and up kernel won 29/48 isolated pairs and 26/48 whole-chat pairs against stock. Keep the default unchanged.

The [recurrent projection study](research/step/REPORT.md) measured the individual groups and tested residual fusion. Fusing the down projections lost time. Reusing inputs across two Q5_K rows saved 14.02% in the recurrent input group and 2.61% on complete 64-token chats against stock. Keep `--mojo-qkv` optional. Combining it with the new state update changed a greedy token in a 512-token story.

The [recurrent output and FFN study](research/fuse/REPORT.md) saved 1.66% in median chat time against stock on 12 unseen conversations. Only one averaged 10% savings. Both recurrent fusions together tied the previous Q5_K kernel on an independent decode retest. All five gate/up variants lost in screening. Keep the CLI unchanged.

Next, isolate weight reads and unpacking in the Q4_K gate/up kernel. Compare one change at a time with Q5_K alone on unprofiled decode steps. Track first text and sustained decode separately before testing new held-out chats.

## Looped transformers · next model work

Implement one fixed-depth reference before adding dynamic exits. The native backend needs an execution path for each architecture. Repeating the existing Qwen3.5 layer list would omit trained operations and produce different logits.

| Target | Checkpoint metadata | First implementation |
|---|---|---|
| [LoopRes-Qwen3-1.7B](https://huggingface.co/oahzxl/LoopRes-Qwen3-1.7B/blob/main/config.json) | `LoopResForCausalLM`, 28 layers, `loop_layers=[7,21]`, `steps=3`, `previous_step=1` | Follow the [reference implementation](https://github.com/NUS-HPC-AI-Lab/LoopRes). Run the prefix once, repeat the shared block with its learned cross-loop residual attention, then run the final layers once. Verify the loop boundaries and residual sources against the reference trace. |
| [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/blob/main/config.json) | `OuroForCausalLM`, 24 layers, `total_ut_steps=4` | First match four fixed recurrent steps. Then implement the [trained exit policy](https://huggingface.co/ByteDance/Ouro-1.4B) and compare exit decisions, actual steps and answer quality against fixed depth. |

1. Pin checkpoint and reference code revisions. Inspect tensor names, shapes, tokenizer, position handling and cache rules before allocating tensors. Keep configuration and weights local and reject unknown architecture metadata.
2. Reuse tokenization, projection, RoPE, attention and sampling operators where the shapes and semantics agree. Share immutable weights across iterations. Trace the residual sources, intermediate activations and KV updates by logical step and layer so an earlier iteration cannot overwrite state needed by a later one.
3. Check one prefill and two decode steps against the reference, including per-step activations and final logits. Then test greedy generation, prompt reuse, two independent conversations and cancellation. Record memory per context token and latency per recurrent step.
4. Only after numerical parity, add Metal kernels for measured costs. Evaluate fewer steps and early exit as quality/latency tradeoffs. Keep speculative decoding off until rollback restores every iteration's state.

Neither looped checkpoint is installed or runnable in this checkout yet. The GUI remains last.
