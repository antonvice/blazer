<div align="center">

# 🔥 Blazer

**Local language models on Apple Silicon**

Mojo · Metal · GGUF · MLX &nbsp; / &nbsp; **v0.2.0-dev**

[Get started](#build-and-reproduce-on-the-mac) · [Chat](#in-the-terminal) · [Local API](#serve-a-model) · [Benchmarks](#m4-benchmarks) · [Roadmap](ROADMAP.md) · [Research](research/README.md)

</div>

Run a small model entirely in memory, or give a larger mixture of experts a budget and stream missing weights from SSD. Preview the tradeoffs before you start. See the speed, memory use and amount of conversation history reused as you chat.

[![Selected lines from an M4 preview for Qwen4 35B with a 12 GiB planning budget.](research/release/terminal.svg)](#fit-a-gguf-to-mac-memory)

Blazer uses a Mojo launcher and memory planner, a pinned llama.cpp backend for GGUF, and MLX-LM for local MLX directories. [Specialized Mojo and Metal workers](#run-the-specialized-workers) are opt-in. The new terminal and automatic 35B workflow are in development. [See the M4 checks](research/release/README.md#first-m4-run).

## Build and reproduce on the Mac

Start with the default **Qwen3.5-4B Q4_K_M** on Metal. You'll need Apple Silicon, Xcode Command Line Tools, CMake, rsync and uv. The following steps use the [pinned backend and model](engine/models.json). The model download is about 2.74 GB.

```bash
git clone https://github.com/antonvice/blazer.git
cd blazer
uv venv --python 3.12 .cache/mojo
source .cache/mojo/bin/activate
uv pip install mojo==1.2.0 huggingface_hub==1.22.0
./engine/build.sh --native
./blazer fetch qwen3.5-4b
./blazer run "Why does the Moon look larger near the horizon?" --tokens 128
```

### Choose a device

```sh
./blazer devices
./blazer run --device auto --explain
./blazer run --device metal "What is a solar eclipse?"
```

For GGUF, `--device auto` is the default. Blazer asks the linked backend which devices it can use. It prefers Metal on Apple Silicon, then the supported GPU with the most free memory, then CPU. Override with `cpu`, `metal`, `cuda`, `rocm` or an exact ID from `./blazer devices`, such as `MTL0`. An unavailable explicit choice fails. The separate `--auto` flag enables [memory planning](#fit-a-gguf-to-mac-memory).

**Apple Silicon first.** We verified CPU and Metal on M4. The Linux build can select NVIDIA CUDA or AMD ROCm when it detects the corresponding GPU and toolkit. To select one explicitly, run one of these on the target host with its toolchain installed.

```sh
BLAZER_BACKEND=cuda ./engine/build.sh --native
BLAZER_BACKEND=rocm ./engine/build.sh --native
```

Build one backend per installation. CUDA and ROCm use the pinned GGUF worker's layer fitting by default. Blazer's SSD expert cache requires Metal. Discrete GPU selection passed simulated tests. Physical NVIDIA, AMD and M5 measurements are pending.

### In the terminal

| Model | Download once | Use it for |
|---|---|---|
| [Qwen3.5 4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) · Q4_K_M | `./blazer fetch qwen3.5-4b` | Everyday chat, 2.74 GB, default |
| [Qwen4 35B A3B Heretic v3](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF) · UD-Q4_K_XL | `./blazer fetch qwen4-35b` | Experimental automatic placement, two shards totaling 36.24 GB |

Fetch verifies pinned SHA-256 digests. The larger model is a modified checkpoint with a lazily read embedding table. File size alone doesn't tell you how much memory it will use. The older `moe` alias still selects Qwen3.5.

Already have a GGUF? Pass its path with `--model`. The native GGUF CLI and server run without Python after setup. Existing checkouts should rebuild with `./engine/build.sh --native` before using the new flags. Existing scripts can still call `./qwen`.

```bash
./blazer chat
./blazer run --device cpu "Explain a heat pump in two sentences."
./blazer run --model /path/to/model.gguf --context 8192 "Write a haiku."
./blazer run --draft "Change port 8080 to 9090. Copy everything else exactly. The server listens on port 8080 and flushes pending writes every fifteen seconds."
./blazer run --plain "Give me a one-line commit message." > message.txt
./blazer --help-all
```

In GGUF chat, type `/read notes.md` to stage a file, then ask a question. Use `/regen` to retry, `/clear` to start over, `/help` for commands and `/exit` to quit. The default window is 4,096 tokens including the template and up to 256 reply tokens. Try `--draft` for verbatim edits or extraction.

**Reading the footer** · First text starts when the backend assigns the request. It may include reasoning and excludes model loading and queue time. The other figures show decode tokens/s, reused prompt tokens and the process's lifetime peak physical footprint on macOS or peak RSS on Linux. These counters go to stderr for interactive GGUF runs. Use `--stats` to request them in a pipeline or server, `NO_COLOR=1` for uncolored text, or `--plain` for simple terminal output without the automatic footer.

### Fit a GGUF to Mac memory

Start with `--auto --explain` to inspect the plan. Blazer estimates available RAM, weights and attention storage for the requested context. It tries resident weights first, then Q8 KV where supported. For a mixture of experts (MoE) it can keep a bounded Metal cache and read missing experts from the GGUF. Dense models need room for all their weights. The `qwen4-35b` alias enables automatic planning. Other GGUFs opt in with `--auto`. The preview reads metadata and may sample file throughput when SSD streaming is selected. Speed stays **Unmeasured** until a matching benchmark exists.

```bash
./blazer chat qwen4-35b --memory-mib 12288 --explain
./blazer chat qwen4-35b --memory-mib 12288
./blazer run --auto --context 65536 --explain
./blazer chat --model /path/to/moe.gguf --auto --context 8192
./blazer serve --model /path/to/moe.gguf --moe-cache-mib 4096 --ssd-experts --expert-stats
```

`--memory-mib N` limits the planner's estimate. macOS can use more memory. Use `--cache-type-k q8_0 --cache-type-v q8_0` to request quantized KV explicitly. Streaming trades extra reads for lower resident memory and can slow generation significantly. See the [settings guide](research/ssd/README.md) and [36.24 GB Qwen4 MoE test on a 32 GiB Mac](research/qwen4-ssd/README.md).

### Make a Blazer Quant GGUF

This experimental command takes a floating-point GGUF, its calibration statistics and a quantized control for the same model. It uses the control as the size budget. For a split source or control, pass its first numbered shard. The exporter writes one GGUF to a new directory under `.cache/quant`. It needs Node and the [native build](#build-and-reproduce-on-the-mac).

```bash
cmake --build .cache/native/build --target llama-quantize llama-imatrix -j 4
sh research/blazer-quant/build.sh
model=$(./blazer quantize original.gguf imatrix.gguf control.gguf) &&
  ./blazer chat --model "$model"
```

To include real GPU timings, use `./blazer quantize --hardware original.gguf imatrix.gguf control.gguf` with a single dense source. It benchmarks the current GPU and keeps the original allocation if no proposal passes all four timing rounds under the error limit. [How hardware selection works](research/blazer-quant/hardware/README.md)

For the default 4B server, [measure the local Metal workers](research/blazer-quant/hardware/README.md#local-serving-profiles) on an M4 or M5. Run `python3 research/blazer-quant/hardware/tune.py` after building the overlays. Check the selection with `./blazer serve --auto --explain`. Our M4 kept standard Metal.

The exporter checks every requested tensor type and the complete file size. In the [4B M4 trial](research/blazer-quant/m4.md), Blazer reduced average divergence from BF16 by 26.4% on one document at nearly identical file size to local Q4_K_M. The paired chat requests took 5.1% longer. Q4_K_M remains the default.

[4B fidelity by section](research/blazer-quant/4b/fidelity.svg) · [4B and 35B chat timings](research/blazer-quant/m4.svg) · [Reproduce the first export](research/blazer-quant/first/README.md#reproduce) · [How precision is assigned](research/blazer-quant/README.md#implemented-baseline)

### Use a local MLX checkpoint

Install MLX-LM once in its own environment. Point Blazer at the directory containing the model's `config.json`, tokenizer and weights. Add `--explain` to see the selected backend before loading weights.

```bash
uv venv --python 3.13 .cache/bench001/lm
uv pip install --python .cache/bench001/lm/bin/python mlx-lm==0.32.2 mlx==0.32.4
./blazer run --model /path/to/mlx-directory "What causes tides?" --tokens 96
```

### Serve a model

```bash
./blazer serve --port 8080
```

From a second terminal, call the loopback API. Stop the server with Ctrl+C.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 + 25? Reply with digits only."}],"temperature":0,"max_tokens":16}'
```

Pass `--model` to serve a different GGUF or an MLX directory. For MLX-LM, include `"model":"default_model"` in the request body. Keep these development servers on a trusted machine.

## M4 benchmarks

[![Blazer finished sooner than Uzu on 26 of 30 chats using identical Mirai 4B-S weights. Median time saved was 8.17 percent.](research/blazer/uzu.svg)](research/v0.01/README.md)

On the same Mirai weights, Blazer decoded at **17.65 tokens/s** versus Uzu's **15.92**. Uzu delivered the first token sooner. For a 128-token answer, Blazer finished in a median **7.56 seconds** versus **8.23**. [See every request](research/v0.01/requests.csv) or [build the Mirai worker](#run-the-specialized-workers).

These are selected experiments on one 32 GB M4 MacBook Air. Each row has its own workload and baseline. Percentages are median changes across matched requests except for the single 64K memory measurement.

| Workload | Comparison | Blazer result | What to know |
|---|---|---|---|
| [30 chats, 128 tokens](research/v0.01/README.md) | Same Mirai 4B-S weights vs Uzu 0.7.5 | **8.17% less time** · 26/30 wins | All answers matched after trimming whitespace. Backend first token took 269 vs 225 ms. |
| [30 chats, 128–512 tokens](research/affine-smart/late/README.md) | Adaptive MTP vs MLX-LM, same 4-bit target | **7.9% faster decode** · 23/30 wins | Gain fell to 0.8% at 512 tokens. Only 2/30 continuations matched exactly. |
| [Editing and extraction](research/4b-followup/REPORT.md) | Mojo draft vs llama.cpp built-in lookup, same Q4_K_M | **18.3% less time** · 23/24 wins | Four prompts repeated six times. All greedy outputs matched within each task. |
| [10 conversations, 128 tokens](research/long50/REPORT.md#modular-max-on-the-same-conversations) | Experimental BF16 GGUF with Q4 draft vs MAX 26.7.0 BF16 without MTP | **32.4% less time** · 10/10 wins | Different generation settings. Only one answer matched exactly. |
| [65,536-token document](research/affine-flash/README.md) | Shared Q4 and fused attention vs MLX-LM, same 4-bit target | **57.3% lower peak process footprint** · 5.57 vs 13.04 GB | One run each. MLX reached the first token in 743 s vs 861 s for Blazer. |

**Where the lead disappears.** On [50 longer replies](research/long50/REPORT.md) with the same Q4_K_M target, experimental MTP beat plain llama.cpp on 25/50 and saved just 0.26% at the median. The [latest projection tiles](research/affine-recurrent/README.md) also gave mixed results under memory pressure. Both remain experiments.

### Same 30 prompts, different quantizations

Warm HTTP requests, eight languages, 128-token cap, one benchmark engine loaded at a time, Low Power Mode on. Only Blazer and Uzu used identical weights. The other rows compare complete setups with different quantizations. The last column covers a separate set of short factual and formatting checks.

| Runtime | Qwen3.5-4B weights | Decode tok/s ↑ | Full request ↓ | Reached 128 tokens | Checks |
|---|---|---:|---:|---:|---:|
| **Blazer** | Mirai 4B-S | **17.65** | **7.56 s** | 30/30 | 11/12 |
| Uzu 0.7.5 | Mirai 4B-S | 15.92 | 8.23 s | 30/30 | 11/12 |
| MLX-LM | 4-bit affine | 15.99 | 8.40 s | 30/30 | 12/12 |
| llama.cpp | Q4_K_M | 11.29 | 11.68 s | 30/30 | 12/12 |
| MLX-LM | 2-bit affine | 21.35 | 6.29 s | 30/30 | 0/12 |
| llama.cpp | Q2_K | 13.25 | 9.26 s | 16/30 | 5/12 |

The Mirai worker saved a median **11.9%** against MLX 4-bit (24/30 wins) and **35.5%** against llama.cpp Q4_K_M (30/30 wins). The weight format changes in both comparisons, so the gains include the effect of quantization. MLX 2-bit was fastest, but this particular conversion failed every short check. For everyday use, start with 4-bit.

[Full comparison](research/v0.01/README.md) · [180 requests](research/v0.01/requests.csv) · [Answers](research/v0.01/answers.json) · [Protocol](research/v0.01/protocol.md) · [Recalculate the highlights with Node](research/blazer/highlights.mjs)

## Run the specialized workers

The quick start builds the GGUF path. These experimental commands require the weights and GPU builds linked below. The measurements cover the base M4. M5 performance remains unverified.

| Goal | Command after setup | Instructions |
|---|---|---|
| Try the worker measured against Uzu | `./blazer mirai --chat 128` | [Mirai 4B-S setup](research/uzu/REPRODUCE.md) · [Benchmark build](research/v0.01/REPRODUCE.md) |
| Use adaptive multi-token prediction | `./blazer mlx --mtp-adaptive "Plan a weekend hike." 256` | [4-bit target and draft head](research/affine-long/REPRODUCE.md) |
| Process a long document | `./blazer mlx --mtp-flash --stdin 128 < prompt.txt` | [Fused attention setup](research/affine-flash/REPRODUCE.md) |

The Mirai worker shares 1,024 tokens between prompt and answer. The long-context MLX workers allow 66,560 total tokens, including the template. The `mlx4` alias selects a compatible worker for short enough inputs on the base M4 and otherwise uses MLX-LM. An explicit MLX directory always selects MLX-LM.

For larger GGUFs, the [Muse Glimmer 1.5 IQ3_XXS smoke test](research/affine-recurrent/README.md#local-model-support) verified one final answer on Metal. For images, model discovery, CPU tuning and the older Qwen MoE experiments, see the [full guide](GUIDE.md).

## v0.2 roadmap

**v0.2 · Fit, chat, verify.** Choose a memory budget, check the proposed plan, then compare it with the running server. The 4B and 35B paths have run on an M4. Session quality and paired benchmarks remain open release checks. The [earlier 35B study](research/qwen4-scheduler/README.md) used fixed settings and an older baseline.

| Next | What changes |
|---|---|
| [v0.3](ROADMAP.md#path-to-v10) | Compare compatible models and quants before downloading. |
| v0.4 | Reuse long documents across questions, edits and tool calls. |
| v0.5 | Give GGUF and MLX the same planning tools across tested Macs. |
| v1.0 | Install a versioned local runtime with a stable API and published compatibility results. |

[**Blazer Quant**](research/blazer-quant/README.md) is a parallel experiment in assigning precision under a file and expert cache budget. The [first 0.8B export](research/blazer-quant/first/README.md) used 541.83 MB and matched Unsloth’s larger file on 7 of 12 short checks. The [Qwen4 35B experiment](research/blazer-quant/qwen4/README.md) refits the expert scales from BF16 and selects packed weights from Ora and Unsloth. Both files are credited as sources. The 2.64-bit decoder and shared embedding table total 23.38 GB. Mirai still needs a compatible host.

[Release criteria](ROADMAP.md#v02) · [Test protocol](research/release/README.md) · [Engine comparison](research/blazer/v0.2.md) · [Architecture](research/blazer/launch/Blazer.pdf) · [Model guide](GUIDE.md) · [Kernel notes](research/KERNELS.md)
