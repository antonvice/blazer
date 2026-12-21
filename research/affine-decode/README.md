# Qwen3.5-4B decode on Apple M4

**Keep the current tiled worker as the default.** The experimental path preserves its greedy outputs and shortens individual steps in replay. The complete requests do not establish a consistent speedup.

```bash
./qwen mlx "Explain why wet clothes dry faster in a breeze." 48
./qwen mlx --fused "Explain why wet clothes dry faster in a breeze." 48
```

Both commands use the same local group-64 MLX 4-bit checkpoint. The second runs the [Mojo decode kernels](../../experiments/affine_decode.mojo) and [Metal scheduling changes](worker.patch). The stock MLX package and model files stay untouched.

## What transferred from the labs

- [DeepSeek's inference overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) separates prefill from decode and overlaps computation and communication. Its multi-node expert layout addresses a different workload. [FlashMLA's kernel analysis](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20250422-new-kernel-deep-dive.md) starts by examining work per byte. Here the packed projections alone address about 2.37 GB of weights and affine metadata for one generated token. This counts logical reads. Actual DRAM throughput remains unmeasured.
- [SGLang's Qwen3.5 path](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3_5.py) supports merged gate and up projections. We already packed those rows together. Inspired by [SGLang's low-latency work](https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/), we also performed the activation multiply and residual additions as the projection kernels wrote their results.
- [SGLang's MLX scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/hardware_backend/mlx/scheduler_mixin.py) chains two in-flight GPU graphs using lazy tokens. Our greedy single-request variant keeps the previous token in a Metal buffer and records the next command during GPU execution. It waits for the stop decision before submission, preventing a discarded token from modifying recurrent state. We still have a CPU completion wait per generated token.

## Measurements

![Single-token GPU stages and submission gaps](profile.png)

The [baseline stage counters](stages.jsonl) split the encoders on 96 single-token steps following three different prompts. Shares use each stage's median divided by the sum of those medians. The five projection groups account for 88.8%. Gate and up alone use 32.9%, while full attention uses 1.1%. Recurrent updates are measured separately. These shares apply to short inputs. [Unsplit timestamps](steps.jsonl) give a separate baseline for per-step cost.

The [screen](probe.mm) compares 18 specializations using real packed layers with a deterministic activation. It changes unpacking, fusion and the number of rows computed by one SIMD group. Three passes per role with 14 timed calls per variant rotate and reverse the order. Every output matched on the untimed checks. The selected path splits packed nibbles into exact half-precision integers, keeps FP32 accumulation order and preserves BF16 rounding boundaries. Four rows are used for gate/up and the attention output. Eight are used for down, attention input and vocabulary. [Other variants](variants.mojo) remain available for reproduction.

Fusing 32 SwiGLU and 64 residual launches cuts the projection graph from 355 to 259 dispatches per decode step in the [fusion-only trace](fused.jsonl). The combined path also launches one GPU embedding lookup. [Calibration](cal.jsonl) compared the control, fusion alone, overlap alone and both, on the same three prompts. The median gap fell from 1.51 to 0.84 ms, a small fraction of one decode step. All token sequences and the digest of the four final logit vectors including warmup matched. Calibration ran in one order and serves as a diagnostic.

![Observed speed and paired changes on the 18 chats](chats.png)

The [chat trial](chats.jsonl) used the other 18 multilingual prompts from the previous [OpenAssistant corpus](../uzu-early/sources.json), held out of the [tiled prefill study](../affine-tile/README.md). All replies reached 48 tokens. Each process handled one warmup, three chats, and two separate short checks. Each of the six engine orders ran once. Processes did not overlap. Low power mode stayed on. Worker timings exclude startup, warmup and IPC. MLX-LM uses the existing Python adapter. Decode speed is 47 divided by seconds from first token to completion.

| Worker | Median first token | Median decode | Median full reply | Short checks |
|---|---:|---:|---:|---:|
| Previous Mojo | 513 ms | 13.11 tok/s | 4.061 s | 12/12 |
| Fused and overlapped | 448 ms | 13.68 tok/s | 3.905 s | 12/12 |
| Stock MLX-LM | 415 ms | 12.94 tok/s | 4.070 s | 12/12 |

The table uses separate medians. The comparisons below measure the percentage change on each matching prompt first. Positive numbers favor the candidate. Timing variation is large enough to reverse the ranking. First-token changes cannot be attributed to faster prefill since the prefill kernels are unchanged.

| Comparator | Decode gain, median [95% interval] | Decode wins | Request time saved [95% interval] | Request wins | Identical replies |
|---|---:|---:|---:|---:|---:|
| Previous Mojo | −4.9% [−18.3, +10.2] | 7/18 | −4.1% [−18.4, +8.8] | 8/18 | 18/18 |
| MLX-LM | +1.5% [−13.3, +17.8] | 11/18 | +4.2% [−19.0, +14.1] | 10/18 | 11/18 |

Intervals resample the six three-chat blocks 10,000 times. These are descriptive estimates on one device. Stock MLX-LM generated different continuations on seven chats. Exact parity refers to the previous Mojo worker.

### Why test twice more?

[Token replay](replay.jsonl) alternated AB/BA within each prompt, with one copy of the weights, independent histories and a shared forced token stream. The diagnostic compared all 248,320 logits, recurrent matrices, convolution histories and active KV cache bytes at 99 boundaries, including three prefills. Every comparison matched. Excluding prefill, the new path saved a median 10.7% wall time on a step and won 66/96 steps. The extra state comparisons and switching alter the workload. These results cannot be extrapolated to full requests.

[Complete-request pairs](pair.jsonl) used one loaded checkpoint, alternating control-first and candidate-first by chat in a separate diagnostic worker. Each request started from cleared state. All 36 generated token sequences matched the frozen control. The candidate won **9/18** decode comparisons with a median **+0.14%** gain [−9.3%, +13.1%]. It saved a median 1.1% on complete requests [−9.2%, +9.7%], winning 10/18. These intervals resample whole chat pairs. This result is consistent with a tie.

## What should we try next?

I replayed [the existing Mojo lookup drafter](../../engine/draft.mojo) on the old worker's actual replies with access only to tokens already seen. With its usual three-token match and 16-token cap it accepted 26 draft tokens, reducing 846 ordinary decode steps to an ideal 820 verification steps. Even charging zero for drafting and one ordinary step per verification gives just 3.2% more throughput. Lowering the minimum match to two tokens raised that optimistic estimate to 5.5%. This limit applies to the tested lookup algorithm and replies. Repetitive edits remain [a separate use case](../4b-draft/REPORT.md).

The more promising experiment for conversation is a compatible **trained draft head plus a two-token verifier**. The current MLX file has no MTP tensors. The existing GGUF MTP implementation uses a different backend. Start by testing the extra head against the exact MLX checkpoint, verifying two rows per weight load, and restoring both recurrent and attention state on rejection. Measure draft/verify/rollback costs before enabling prediction. For one proposed token with acceptance probability p, break even when average total cycle time is below (1 + p) times the ordinary step. [SGLang's confidence-based verification](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/) gives a useful framework for measuring the tradeoff. The result here is a proposed test, with no measured MTP gain on MLX yet.

[Commands](REPRODUCE.md) · [Statistics](stats.json) · [Same-process pairs](pair.jsonl) · [Token comparison](replay.jsonl) · [Lookup replay](lookup.jsonl) · [Evidence hashes](sha256.txt) · [Local build hashes](binaries.sha256)
