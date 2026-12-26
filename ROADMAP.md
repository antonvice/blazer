# Blazer · Mac inference roadmap

**Blazer should find the fastest verified way to finish a request on the Mac you have, while leaving room for your other work.** You choose the model, the context you need and a memory budget. Blazer should explain the tradeoffs, run the same plan it showed you and report what actually happened.

[Current capabilities](README.md) · [Evidence and competing engines](research/blazer/v0.2.md) · [Path to v1.0](#path-to-v10)

## v0.2

**One supported workflow.** A developer on an M4 MacBook Air with 32 GiB should be able to start a Qwen4 35B MoE chat, ask follow-ups through the local API and get a useful alternative when the requested context will not fit. Qwen3.5 4B covers the everyday case where all weights fit. This is the **v0.2.0-dev** target. In the [first M4 run](research/release/README.md#first-m4-run), both models generated, reused history and recovered from cancellation. Both failed strict answer checks. Release validation remains open.

| Workstream | In the development tree | Still to prove on the Mac |
|---|---|---|
| Install | `fetch` aliases, pinned files and hashes, split GGUF checks | Repeat installation on a clean checkout without previously cached weights |
| Plan | Mojo memory estimate, KV and expert controls, reply allowance and shortfall messages | The 12 GiB plan matched one 35B launch. Test other budgets and collect speed profiles. |
| Chat | Terminal styling, file and retry controls, plain mode, per-request counters and a context guard | Real color and plain modes passed. Verify recovery with large files and memory pressure. |
| Serve | [Session tests](experiments/mac_sessions.py) for five turns, edited history, cancellation and isolation | Ten 4B sessions and one 35B session ran. Repeat the full 35B panel and examine exact answer failures. |
| Measure | [30-chat runner](research/release/README.md), mock stream checks and routing wait counters | Freeze settings, run paired trials and report quality, memory and uncertainty |

**Parallel research** · [Blazer Quant](research/blazer-quant/README.md) uses standard GGUF formats and a per-tensor allocation recipe. The [first dense export](research/blazer-quant/first/README.md) reproduced byte for byte. The [4B export and 35B baselines](research/blazer-quant/m4.md) show a 4B fidelity gain with slower chat. The [hardware option](research/blazer-quant/hardware/README.md) measures single-token GPU matrix operations. The [35B scale-fitting experiment](research/blazer-quant/qwen4/README.md) passed the 23.39 GB complete-file budget. Next test new domains and strict formatting before recommending either release. Test whether smaller expert weights reduce stalls enough to justify the quality cost. Ship a quant only after measuring the complete file, answer quality and time at a matched memory budget.

**Give the larger model a job to earn.** Run the same code edits with tests, document questions with known answers and structured extractions on both sizes. Report correct completions, time and memory together. If 4B solves a task as reliably and sooner, recommend it. Keep model choice explicit.

### What to ship, in order

1. **Make the result reproducible.** Give the [two-shard Qwen4 GGUF](research/qwen4-ssd/README.md#model-and-placement) a pinned, opt-in download and a distinct model name. Keep the existing `moe` alias for Qwen3.5. Validate both shards. Test a clean build, download, `run`, `chat` and loopback `serve` without relying on a developer's cache. Document runtime and model licenses before distributing binaries or weights.
2. **Make `--auto --explain` useful before loading.** Show model and quant, requested context, reply allowance, estimated active weights, KV precision, expert budget, batch and fallback reasons. Distinguish a planning estimate from a hard limit. Preserve explicit settings. If the plan fails, give a smaller tested context or the memory shortfall. Report speed only for a matching measured profile. Show “unmeasured” otherwise.
3. **Verify the plan in the running server.** Compare actual placement with the preview under the same available memory. Explain changes made by backend fitting. Show first visible text, generation rate, peak physical footprint and reused prompt tokens. Keep reports local and exclude prompt contents. Reuse the existing server and counters.
4. **Make returning to a conversation fast and correct.** Exercise a five-turn coding session with a shared document, an edited prefix and an unrelated second client. Verify prefix reuse against a fresh run, including recurrent state where applicable. Test cancellation, retry, a full window and one token over. A single worker may queue clients. No cross-session output or silent truncation.
5. **Prove the default.** Compare the public CLI and API against tuned alternatives using the protocol below. Prefer the existing backend whenever it wins. Keep experimental flags out of the quick start.

### Release checks

| Question | Proposed pass condition |
|---|---|
| Can someone reproduce it? | A clean checkout on M4 runs both supported checkpoints. Missing shards, impossible budgets and unsupported options fail with actionable messages. Publish exact builds, weight hashes and supported contexts. |
| Is the answer preserved? | At fixed weights, precision and settings, verify greedy IDs and visible text for scheduling changes. Compare forced-token logits and state on divergence. Test accepted and rejected drafts before enabling any speculation. Report different precision separately. |
| Does automatic selection help? | Freeze the candidate settings on development prompts. On held-out requests, automatic selection takes at most 10% longer than the fastest eligible fixed configuration per workload and budget, using paired geometric mean total time. Publish failures and memory pressure alongside timings. |
| Can we claim a speed win? | Require at least 10% less complete-request time against the best tuned matching baseline in a named workload, with a paired 95% interval excluding zero savings and a repeat in reverse order. Hold quality and memory constraints fixed. A useful planner can ship without this claim. |
| Does the Mac stay usable? | Separate load and steady-state peaks. Record process footprint, RSS, system pressure, swap change and disk reads. Reject defaults that repeatedly cause critical pressure or sustained swapping under the stated test conditions. |

Run one engine at a time. Use 30 new chats with 128–512 token output budgets, plus ten five-turn sessions and separate 4K and 16K documents with room for answers. Report cold start, warm first text, follow-up first text, sustained decode, complete time and answer checks by workload. Include sample counts. Test 4 and 8 GiB expert caches where safe, then compare automatic plans under the same overall memory allowance. [Baseline and experiment design](research/blazer/v0.2.md#the-next-comparison).

### Performance work

- **Decode first for chat.** Measure Metal execution, idle gaps, routing readback and blocking weight transfers separately. Try GPU lookup for resident experts only if synchronization leaves measurable idle time. Preserve verified routing, slot lifetimes and eviction accounting on misses.
- **Prompt processing first for documents.** Test the batch and Metal bank choices around the planner threshold. Compare overlap of known reads with useful computation against demand reads. For follow-ups, measure how much prompt work can be skipped safely before optimizing the remaining work.
- **Mojo first for code we own.** Keep planning and scheduling in Mojo. Use packed Mojo GPU kernels where a full profile identifies a compute bottleneck. Keep existing Metal kernels when faster. Use assembly for isolated CPU hot spots with a measured advantage.

Defer a larger neural scheduler, default MTP, a 64K speed claim and the GUI. The [existing experiments](#engineering-notes) stay available. M5 needs its own measurements.

## Path to v1.0

| Milestone | What the user gains | Proof before expanding |
|---|---|---|
| v0.3 · Model choice | Inspect compatible Hugging Face files before download and recommend a quant and context for the Mac. | A second MoE family plus a resident dense family use the same planner. Check Muse Glimmer 1.5 beyond its smoke test. Compare quality separately across quants. |
| v0.4 · Longer sessions | Reuse verified prefixes across document questions and tool calls. Balance memory for expert weights, KV and recurrent state as history grows. | Measure 2K, 16K, 32K and 64K documents, repeated turns and edits. Verify late logits, retrieval, cancellations and isolation. Support only the lengths that pass. |
| v0.5 · More Macs and formats | Give GGUF and MLX users the same planning and reporting experience. Choose ordinary decoding, lookup or trained MTP when supported. | Validate M4 and M5 separately, including a lower-memory Mac. Require independent tests for each format and backend. Keep unmeasured configurations explicit. |
| v1.0 · Dependable local runtime | Install a versioned release, run offline and connect an editor or agent through a stable local API. | Publish a tested model/chip matrix, reproducible performance reports, upgrade and rollback instructions. Pass sustained sessions, pressure recovery, streaming and tool-call tests from a clean install. |

**Hardware order** · Apple Silicon stays first. [Device selection](README.md#choose-a-device) uses the native GGUF registry. M4 CPU and Metal generated text. Linux CUDA and ROCm build selection and device routing have synthetic coverage. Verify on NVIDIA, then AMD, with the same GGUF and prompts. Check actual offload, first text, decode, host RSS and VRAM separately before tuning kernels. Keep looped models on a separate research track and the GUI last.

## Engineering notes

### Long-context attention

**Long-context evidence.** The [four-layer replay](research/affine-recurrent/README.md#how-context-changes-the-bottleneck) put 56.4% of measured GPU stage time in attention over history near 64K. The [full document run](research/affine-flash/README.md) used 57.3% less peak process memory than MLX-LM, but delivered the first token 118 seconds later. The replay suggests where to look. Only the full request can tell us whether the change helped.

**Follow-up tests.** [Complete requests and Mojo kernel trials](research/affine-share/README.md) show that compact saved 0.7% and 5.1% to first token at 8K versus the default. At 64K the adaptive version used 78 MB less peak process memory and took 13.8% longer than the default. Keep both changes opt-in. Profile projections and attention through a full request on a quiet device before changing the defaults.

### Qwen3.5 · multi-token prediction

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

For the next GGUF decode experiment, isolate weight reads and unpacking in the Q4_K gate/up kernel. Compare one change at a time with Q5_K alone on unprofiled decode steps. Track first text and sustained decode separately before testing new held-out chats.

### Looped transformers · next model work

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
