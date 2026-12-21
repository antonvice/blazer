# Blazer 🔥

**Run language models locally on Apple Silicon.** Blazer pairs a Mojo CLI with custom Metal kernels for selected Qwen models. It also runs compatible GGUF files through a pinned llama.cpp build and local MLX checkpoints through MLX-LM.

[Quick start](#build-and-reproduce-on-the-mac) · [Local API](#serve-a-model) · [Benchmarks](#m4-benchmarks) · [v0.2 roadmap](#v02-roadmap) · [Model guide](GUIDE.md) · [Research](research/README.md)

[![Blazer finished sooner than Uzu on 26 of 30 chats using identical Mirai 4B-S weights. Median time saved was 8.17 percent.](research/blazer/uzu.svg)](research/v0.01/README.md)

On the same Mirai weights, Blazer decoded at **17.65 tokens/s** versus Uzu's **15.92**. Uzu delivered the first token sooner. For a 128-token answer, Blazer finished in a median **7.56 seconds** versus **8.23**. [See every request](research/v0.01/requests.csv) or [build the Mirai worker](#run-the-specialized-workers).

## Build and reproduce on the Mac

Start with the default **Qwen3.5-4B Q4_K_M** on Metal. You'll need Apple Silicon, Xcode Command Line Tools, CMake, rsync and uv. The following steps use the [pinned backend and model](engine/models.json). The model download is about 2.74 GB.

```bash
git clone https://github.com/antonvice/blazer.git
cd blazer
uv venv --python 3.12 .cache/mojo
source .cache/mojo/bin/activate
uv pip install mojo==1.2.0 huggingface_hub==1.22.0
./engine/build.sh --native
python3 engine/fetch.py --4b
./blazer run "Why does the Moon look larger near the horizon?" --tokens 128
```

Already have a GGUF? Skip the download and pass its path with `--model`. The native GGUF CLI and server run without Python after setup. Existing scripts can still call `./qwen`.

```bash
./blazer chat
./blazer run --device cpu "Explain a heat pump in two sentences."
./blazer run --model /path/to/model.gguf --context 8192 "Write a haiku."
./blazer run --draft "Change port 8080 to 9090. Copy everything else exactly. The server listens on port 8080 and flushes pending writes every fifteen seconds."
./blazer run --explain
./blazer --help
```

Use `--draft` for edits and verbatim extraction. For open-ended writing, start with ordinary decoding. The default GGUF context is 4,096 tokens. In GGUF chat, use `/clear` to reset and `/exit` to quit.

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

We're working toward a CLI that can tell you which model fits your Mac, why it picked a backend and how long you can expect to wait. These are planned milestones.

- **Start long answers sooner.** Cut repeated reads in fused attention. Measure full 16K, 32K and 64K requests against MLX-LM.
- **Make model selection predictable.** Extend `--explain` with quantization, usable context, memory estimates and fallback reasons. Test GGUF and MLX on M4 and M5 separately.
- **Go beyond a single answer.** Validate Muse Glimmer 1.5 IQ3_XXS on longer chats. Test streaming, cancellation and session isolation.
- **Choose when to draft.** Use measured verification cost and acceptance to decide when multi-token prediction helps. Keep ordinary decoding available.

[Full v0.2 plan and release checks](ROADMAP.md#v02) · [Architecture and measurement overview](research/blazer/launch/Blazer.pdf)

[Kernel notes](research/KERNELS.md) · [Research archive](research/README.md) · [Roadmap](ROADMAP.md)
