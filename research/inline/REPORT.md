# Mojo inside the Qwen3.5-4B Metal command stream

**Keep plain Q4_K_M decoding as the default on this M4.** The new `--mojo-ffn` option runs a Mojo GPU kernel inside the existing ggml Metal command encoder. It works for ordinary generation and for one-token MTP verification. The measured Mojo MTP path beat plain stock llama.cpp on 12 of 24 requests. The single-token version won 4 of 24. All 144 responses matched byte for byte within each comparison.

| Workflow | Output cap | Stock tok/s | Mojo tok/s | Paired time vs stock | Wins vs stock | Paired time vs same native workflow |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary decode | 24 | 11.31 | 10.04 | +6.01% | 3/12 | +2.59% |
| Ordinary decode | 32 | 10.79 | 9.72 | +13.27% | 1/12 | +6.15% |
| One-token MTP | 24 | 11.36 | 11.68 | −1.94% | 7/12 | −6.38% |
| One-token MTP | 32 | 10.40 | 10.96 | +1.02% | 5/12 | −0.12% |

Each comparison has its own plain stock control. The last column compares the same native workflow with and without the Mojo kernel. The baseline for those last two rows includes the same MTP head. Times include prompt processing. Decode tok/s starts after first text.

![Individual paired times against stock llama.cpp](requests.png)

## What happened to the microbenchmark win?

The [previous benchmark](../pipeline/REPORT.md#mojo-verification-kernel) measured a 4–5% time saving when eight independent calls reused two activation vectors and the same weights. The real model streams different weights each layer and consumes each layer's output before continuing. This experiment includes those dependencies. It measures target execution through synchronization, including the cost of binding Mojo to ggml. It cannot isolate binding overhead from GPU execution.

| MTP comparison with the existing one-token MTP implementation | Paired target time | Target wins | Paired request time | Request wins |
|---|---:|---:|---:|---:|
| Original chats, 24 tokens | −0.69% | 6/12 | −6.38% | 9/12 |
| Second set, 32 tokens | +0.71% | 5/12 | −0.12% | 6/12 |

![First text, full verification pass and total time against standard MTP](verification.png)

The first result did not repeat. In particular the small, opposite changes in verification time give little reason to credit the kernel for the first block's request-time win. Against **plain stock**, Mojo MTP delivered 4.90% and 3.97% higher median paired decode rates. It won 15/24 decode-rate comparisons. Time to first text was 5.83% and 5.81% longer and won only 5/24. MTP changes drafting, target batch size and prefill, so comparing against standard MTP is needed to distinguish the effect of the kernel.

## Why the integration is different

The [two-token kernel](../../experiments/m4_verify.mojo) performs Q4_K gate and up projections followed by SwiGLU. Each SIMD group produces two adjacent rows per token. It reuses decoded weights across two verifier positions. A new single-token specialization uses the same layout with only one set of accumulators. The CLI loads one library per process. There is no Python in the serving path.

* The [build](../../experiments/build_inline.mjs) takes the Mojo compiler's AIR output and links a Metal library. The [Metal binding](../../experiments/inline_device.inc) passes four GPU addresses with their actual ggml view offsets and declares indirect resource use. It encodes directly on the existing encoder with no new queue, host copy of activations, or extra wait.
* The [fusion check](../../experiments/inline_check.inc) recognizes two Q4_K 9,216 × 2,560 projections of the same contiguous float32 input feeding split SwiGLU. It checks the activation type, source scaling, dimensions, elidable graph outputs and ggml's use counts. The existing fusion machinery checks memory overlap, command boundaries and dependencies. Unmatched operations retain their normal implementations.
* An initial test bound the tensors directly. The kernel expected each slot to contain a pointer, so this failed before model timing. I inspected the generated AIR and corrected the binding. The [graph tests](graph.txt) then had peak errors of 8.94 × 10⁻⁸ for one position and 4.77 × 10⁻⁷ for two. The fallback when the gate output was also requested matched exactly.
* The first MTP block logged only its first 32 dispatches. One belonged to the draft head, leaving direct evidence for target layers 0–30 in that block. The second block traced every dispatch. Each of the 32 target layers ran 220 times, covering 216 measured verification passes and four warm-up passes. Layer 32 is the draft head and was counted separately. Detailed logging adds CPU work to that candidate. Rebuilding the pair library after adding the single-token specialization reproduced the same Metal kernel bytes.

## Correctness

Both MTP servers accepted exactly the same proposals at every step. On the original chats each accepted 108/159, and on the second set 150/216. Combined acceptance was 258/375 or 68.8%. The [per-step records](stages-us.json) reconcile with the token and draft counts returned to the client.

A separate twelve-token dinner request captured all 248,320 logits for both verifier positions and the retained partial state after the first accepted proposal and first rejection. Each state had 55,456,928 serialized bytes, including convolution history, recurrent state and pending replay inputs. [Metadata, hashes and errors](parity.json) compare the modified MTP code to standard MTP. The second row of a rejected pair is discarded. All four greedy choices agreed, including that discarded row.

| Snapshot | Largest absolute logit difference | Largest relative L2 across logit rows | State max absolute | State relative L2 |
|---|---:|---:|---:|---:|
| Accepted, two pending positions | 0.000234 | 0.0000201 | 0.000202 | 0.00000610 |
| Rejected, one pending position | 0.000512 | 0.0000422 | 0.000693 | 0.00000922 |

The numerical differences rule out bit-exact equivalence. These checks cover two points on one short sequence. They leave open how error accumulates in long sessions. The single-token version has the captured layer test and greedy text comparisons only.

The [public CLI check](public.json) used `./qwen run` and the chat endpoint on `./qwen serve`. Default, single-token and MTP servers reproduced the same 24-token follow-up. The default logged no Mojo GPU dispatches. Both opt-in modes used all 32 target layers. The MTP head accepted 9/13 proposals. CPU, lookup, nondefault model and draft width two were rejected with this flag.

## Method

One 32 GB Apple M4 MacBook Air, native macOS processes, pinned Unsloth llama.cpp revision `963971fd`, the same [Q4_K_M weights](../../engine/models.json) and one active request at a time. Each block kept three servers resident, warmed each for eight tokens and rotated their order over three rounds. The client used uncached, identically rendered inputs, greedy generation, disabled thinking, 4,096 context and full Metal offload. The [original chats](../../experiments/conversation.json) and [second set](../../experiments/m4_holdout.json) use different prompts and caps. They cannot isolate length effects. The two MTP arms loaded the same Q4_K_M draft head, with one proposal at a time. Plain stock had no draft head. GPU sampling and asynchronous token feedback from the prior study were disabled.

The client timed the stream from request submission through completion. First text is the first nonempty text chunk. Decode rate uses the remaining tokens divided by time after first text. Each table's per-arm metrics are medians. Paired changes are median ratios within the same prompt and round. Negative time changes favor the candidate. For verification we first took each request's median two-position target duration. A candidate needs matching outputs, at least 10/12 wins against both controls and lower paired time on every prompt for promotion. These are small repeated samples on a shared laptop with about 8.9 GB of system swap occupied. A CLI compilation occurred near the transition between the two single-token tests.

[Raw requests](requests.jsonl) · [Inputs](inputs.json) · [Matched results](summary.json) · [Layer evidence](layers.json) · [Reproduction and CLI](REPRODUCE.md)
