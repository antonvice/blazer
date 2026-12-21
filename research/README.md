# Blazer · Inference experiments on Apple M4

[Recurrent and feed-forward projections](affine-recurrent/README.md) · [GPU stage profile](affine-recurrent/profile.png) · [Context scaling](affine-recurrent/positions.png) · [Stock MLX comparison](affine-recurrent/repeat.png) · [Model compatibility checks including Muse Glimmer](affine-recurrent/models.jsonl). The new tiles gave mixed request results. The long-context worker reuses 65 MiB of attention scratch space.

[Fused attention and shared Q4 projections on M4](affine-flash/README.md) · [64K request](affine-flash/document.png) · [Chunk size](affine-flash/chunks.png) · [Attention kernels](affine-flash/attention.png). The opt-in path saved 18.2% to first token in the fresh 64K comparison. Stock MLX-LM was still quicker.

[Qwen3.5-4B on 128 to 65,536 input tokens](affine-long/README.md) · [Time to first token](affine-long/latency.png) · [Throughput and memory](affine-long/scaling.png) · [Inside a 64K request](affine-long/chunks.png). The adaptive MLX worker now supports long document input on stdin.

[Fused Mojo decode and GPU command overlap](affine-decode/README.md) · [GPU stages](affine-decode/profile.png) · [18 paired chats](affine-decode/chats.png). Same-process decode speed changed by +0.14%. The optimized path remains optional.

[Tiled Mojo prefill on packed MLX weights](affine-tile/README.md) · [Full chats](affine-tile/chats.png) · [Native MLX operator](affine-tile/operator.png). The 4-bit worker saved 53% to first token and 17% overall against its previous kernel on 12 paired chats.

[MLX weights in our Mojo worker](affine/README.md) · [Same-matrix tests](affine/kernels.png) · [Reproduce](affine/REPRODUCE.md). Experimental 2-bit and 4-bit affine decoding, separate from the installed v0.01 default.

**[v0.01 checkpoint](v0.01/README.md)** · [Offline charts and answers](v0.01/Qwen-M4-v0.01.html) · [180 requests](v0.01/requests.csv). Compare the Mirai worker with Uzu, MLX-LM and llama.cpp on the same 30 questions.

Start with the [Qwen3.5-4B fusion study](fuse/REPORT.md), [experiment rules](fuse/program.md), [trial ledger](fuse/results.tsv) and [reproduction instructions](fuse/REPRODUCE.md). Charts live beside the raw measurements in each study. The repository's `results` link keeps historical scripts working.

| Question | Evidence |
|---|---|
| Can the same decoder run a Qwen MoE? | [Qwen3.5-35B-A3B on CPU and Metal](moe/README.md) |
| Which changes could we contribute to Uzu? | [Upstream checkout, patch and measurements](uzu-upstream/README.md) |
| Does submitting after layer one help with the original Mojo projections? | [30 new chats and a three-schedule comparison](uzu-early/README.md) · [Method](uzu-early/METHOD.md) · [Reproduce](uzu-early/REPRODUCE.md) |
| Do packed gate/up, vocabulary scheduling and earlier GPU submission help? | [30 new chats and five charts](uzu-pulse/README.md) · [Method](uzu-pulse/METHOD.md) · [Reproduce](uzu-pulse/REPRODUCE.md) |
| Do a second checkpoint and a faster recurrent kernel help? | [Cache tests, 30 long replies and GPU profiles](uzu-lanes/README.md) · [Method](uzu-lanes/METHOD.md) · [Reproduce](uzu-lanes/REPRODUCE.md) |
| How much faster is a follow-up? | [Session cache, layered Mojo prefill and stock Uzu](uzu-prompt/README.md) · [M4 experiments](uzu-prompt/METHOD.md) |
| Does eight-row packed decode beat Uzu by 10%? | [30 fresh M4 chats](uzu-decode/README.md) · [GPU kernel experiments](uzu-decode/EXPERIMENTS.md) · [Reproduce](uzu-decode/REPRODUCE.md) |
| Can FFN fusion and adaptive tiles save 10% against Uzu? | [30 new chats on M4](uzu-ffn/README.md) · [Kernel experiments](uzu-ffn/EXPERIMENTS.md) · [Reproduce](uzu-ffn/REPRODUCE.md) |
| Does packed prefill improve the first token? | [Isolated M4 trial, memory and 30 new chats vs Uzu](uzu-packed/README.md) · [Engine differences](uzu-packed/DESIGN.md) · [Reproduce](uzu-packed/REPRODUCE.md) |
| How close is packed Mojo to Uzu on the M4? | [Whole-model replay, SME overlap and 30 fresh chats](uzu-force/README.md) · [Reproduce](uzu-force/REPRODUCE.md) |
| How does the 4B-S worker handle long replies? | [SME, INT8 attention and Mojo decompression](uzu-long/README.md) · [Reproduce](uzu-long/REPRODUCE.md) |
| Where does the first Uzu difference appear? | [Activation traces, M4 counters, prefill and SME](uzu-next/README.md) · [Reproduce](uzu-next/REPRODUCE.md) |
| Can we beat Uzu on Mirai's small 4B? | [Paired requests](uzu/README.md) · [M4 memory and kernels](uzu/M4.md) · [Reproduce](uzu/REPRODUCE.md) |
| What changed in ordinary chat? | [Everyday conversation](4b-conversation/REPORT.md) · [After MTP](solo/REPORT.md) · [Q5_K recurrent input](step/REPORT.md) · [Recurrent output and FFN](fuse/REPORT.md) |
| When does drafting help? | [Editing](4b-draft/REPORT.md) · [Follow-up](4b-followup/REPORT.md) · [Adaptive MTP](adaptive/REPORT.md) · [Sustained decode](sustained/REPORT.md) · [16 languages](polyglot/REPORT.md) · [50 longer replies](long50/REPORT.md) |
| Where does GPU time go? | [Dispatch](m4-study/REPORT.md) · [Sampling](pipeline/REPORT.md) · [Bandwidth](traffic/REPORT.md) · [Mojo inside Metal](inline/REPORT.md) · [Two-token](q6/REPORT.md) and [four-token verification](verify30/REPORT.md) |
| What about first text and serving? | [Prompt processing](prompt/REPORT.md) · [Fresh prefill](fresh-prefill/REPORT.md) · [Prefix reuse](prefix-study/REPORT.md) |
| Where did the engine start? | [Kernel roadmap](KERNELS.md) · [Mojo](MOJO.md) · [RMSNorm](RMSNORM.md) · [Inference](inference/REPORT.md) · [CPU experiments](program.md) · [Efficiency](efficiency/REPORT.md) · [0.8B release](mac-release/REPORT.md) |

## Native results on December 12, 2026

Single-threaded synthetic Q4_0 × Q8_0 matvec. The original installed ggml CPU dylib was loaded read-only and called via its exported `ggml_vec_dot_q4_0_q8_0` operator with one row per call; this is not full llama.cpp dispatch or inference. Compiler and library SHA-256 are in the host files. Nine interleaved trials per run; these are medians in microseconds per matvec.

| Matrix (rows × cols) | Run | ggml library row-by-row | NEON two rows | Assembly two rows |
|---|---:|---:|---:|---:|
| 3,584 × 1,024 | 1 | 94.44 | 87.89 | 86.12 |
| 3,584 × 1,024 | 2 | 89.45 | 84.27 | 83.94 |
| 1,024 × 3,584 | 1 | 84.67 | 80.60 | 80.48 |
| 1,024 × 3,584 | 2 | 80.56 | 76.81 | 76.44 |
| 248,320 × 1,024 | 1 | 5,664.50 | 5,362.50 | 5,349.00 |
| 248,320 × 1,024 | 2 | 5,702.50 | 5,388.50 | 5,363.50 |

Across the six comparisons the assembly median was 4.9–8.8% lower than the installed single-row ggml symbol. Against the same two-row structure in C/NEON, it was only 0.1–2.0% lower; the first native run without the dylib even had assembly a little slower than two-row NEON on the large shape. That suggests the two-row organization is worth testing, not a robust assembly-only win. The single-row function-call boundary and actual llama.cpp CPU dispatch can change the comparison. Some runs had large timing outliers. No claim of faster tokens/sec.

All tested outputs and odd-row tails passed the scalar check; largest absolute deviation among the dylib-inclusive runs was about 7.63e-6. The data are generated and do not prove numerical behavior of every real input.

- [First native, standalone](20261212T185914Z.csv)
- [Native with ggml, run 1](20261212T185929Z.csv)
- [Native with ggml, run 2](20261212T185935Z.csv)
- [Cloud scalar smoke test only](20261212T181113Z.csv)

Next: inventory the actual GGUF tensor formats and profile stock CPU decode. If quantized matvec is hot, integrate two-row NEON first in an isolated llama.cpp checkout and measure token throughput against its actual dispatch. Check assembly against that paired version before keeping it. Installed Unsloth source, app, and model files were not modified.

Second operator: [FP32 RMSNorm](RMSNORM.md).
