# Qwen3.5-4B serving experiments on Apple M4

## Reusing an existing conversation

On the M4, prompt reuse made the project's 4B follow-up **3.14× faster in the median pair** (8/8 rounds, paired bootstrap 95% interval 2.90–3.61×). Counting the cost of both turns, the median speedup was **1.63×**. The second request contained 553 tokens. Reuse evaluated 18 and retained 535. The unmodified reference also benefited, at **2.60×** in its median pair.

With reuse enabled in both builds, the project won six of eight follow-ups, with a median ratio of **1.15×** over the reference. The paired interval spans **0.92–1.36×**, including parity. The data establish a benefit from avoiding repeated prompt evaluation. They leave the relative speed of the two engines uncertain.

| Build and setting | First request | Follow-up | Two requests | Peak process physical footprint |
|---|---:|---:|---:|---:|
| Project, reuse off | 7.52 s | 8.30 s | 16.02 s | 477 MiB |
| Project, reuse on | 7.23 s | 2.47 s | 9.89 s | 476 MiB |
| Pristine, reuse off | 7.50 s | 7.35 s | 15.08 s | 455 MiB |
| Pristine, reuse on | 7.41 s | 2.94 s | 10.26 s | 454 MiB |

The table gives separate medians over eight rounds. The speedups above are medians of within-round ratios. The peak physical footprint is the macOS process charge. Clean mapped pages also occupy system memory.

![Paired request times in the project and pristine backend](paired-followups.png)

The 2,048-token initial prompt took 20.22 s on the follow-up with reuse off and 2.65 s with reuse on (one pair). The 4B CPU holdout went from 17.93 to 3.37 s, and the 0.8B Metal holdout from 1.75 to 0.49 s. All 12 four-way comparisons across devices, models and lengths produced the same input hashes and the same 24 generated token IDs on both turns. The graph splits the project server's follow-up time into prompt evaluation and generation. At 512 tokens the bars sum the two component medians.

![Prompt evaluation and generation by prefix length](work-by-context.png)

## Speculative decoding through prompt lookup

With the four-token lookup and an eight-token draft, 4B generated a verbatim continuation at **35.2 tok/s** versus **9.4 tok/s** with regular decoding. The complete 64-token request was **2.41× faster** in the median pair and won all four rounds. On new prose, lookup slowed the median request from **7.68 to 8.73 s** and won one round. The project returned the same generated IDs as regular decoding and pristine llama.cpp in every trial. Use `--prompt-lookup` when the output is expected to reproduce the input. The launcher keeps regular decoding as its default for this checkpoint.

| Task | Project regular | Project lookup | Pristine regular | Pristine lookup | Drafts accepted by project |
|---|---:|---:|---:|---:|---:|
| Verbatim copy | 7.88 s | 3.36 s | 8.81 s | 2.94 s | 224 / 224 |
| New prose | 7.68 s | 8.73 s | 7.05 s | 9.01 s | 4 / 48 |

Each cell is the median complete request across four fresh-server runs. White dots on the bars show every timing observation. The pinned backend implements this drafting method for both engines. [Prompts and binary identities](ngram/environment.json) · [Per-request IDs and timing counters](ngram/round-1.json)

![Speculative prompt lookup versus regular decoding](lookup-decoding.png)

## Extending 4B to an 8K window

On Metal the project consumed **8,160 real input tokens** and generated **32 tokens** in an 8,192-token window. Every generated ID matched pristine llama.cpp. The SHA-256 digests of the full FP32 vocabulary logits and serialized recurrent state also matched after the prompt and at the final generation step. The project reached the first token in **97.74 s** and decoded at **9.22 tok/s**. The reference measured **87.63 s** and **9.30 tok/s**. This was one paired run. The normal launcher now recognizes this exact 8K workload and reports Metal as the sole measured device. [8K launcher explanation](routing-8k.json) CPU coverage in the published sweep extends to 4K. [8K native measurements and hashes](extended-context/MTL0-8192-1.json) · [Prior 4B measurements](../checkpoints/Qwen3.5-4B-Q4_K_M/REPORT.md)

![Native prefill and decode as context grows to 8192](native-context.png)

The context graph includes 32 output tokens at every point. It combines the earlier same-Mac 128-, 1,024- and 4,096-token pairs with the new 8,192-token pair. The 1,024 point is a median of four pairs. Each other point is one pair.

## Serving correctness and numerical behavior

Both public 4B servers passed multi-turn recall, overlapping clients with separate histories, streaming cancellation followed by a fresh request, context boundaries and receipt OCR with reuse enabled. Both reported 21 and 22 cached prompt tokens on the two chat follow-ups. Sending the same histories with `cache_prompt: false` reported zero reuse and returned the same answers. [CPU sessions](sessions/sessions-cpu.json) · [Metal sessions](sessions/sessions-MTL0.json)

A separate Metal test serialized the complete server slot and captured the top eight pre-sampling log probabilities at each generated token. **For the same cache setting, the project and pristine reference matched on both turns**, including the 176,965,468-byte follow-up slot. Switching reuse on changed the follow-up slot and probability digests in both engines while preserving the greedy IDs in this test. For exact reproducibility, pin the cache setting along with the device, weights and build. [Per-mode slot and probability hashes](state-check.json)

The public launcher also ran both switches together. Its two-turn output IDs matched the same server with regular decoding. The follow-up reused 171 tokens. The separate lookup calibration compared regular greedy output with the candidate on two prompts and accepted 30 of 38 draft tokens across its four timed requests. The 0.8B CPU evaluator reproduced its previous input and output hashes, and all 16 tested legacy command combinations were identical. [Public launcher results](launcher.json) · [Legacy evaluator verification](evaluator.json)

## A larger checkpoint on the same Mac

The local Qwen3.5-9B checkpoint consists of two MLX affine 4-bit shards (group size 64, 5.95 GB total). It ran directly through MLX-LM. The GGUF project measurements use its public Metal server. Every test used the same short field-guide prompt (19 input tokens) and generated exactly 32 tokens after warmup. The three exact-answer checks cover arithmetic, extraction and routing.

| Qwen3.5 size | Runtime | Complete request, s | Decode, tok/s | Exact answers |
|---|---|---:|---:|---|
| 0.8B | GGUF | 0.54 | 62.2 | 3 of 3 |
| 0.8B | MLX | 0.62 | 58.5 | 2 of 3 |
| 4B | GGUF | 10.87 / 3.24 | 3.1 / 10.7 | 3 of 3 / 3 of 3 |
| 9B | MLX | 5.05 / 5.98 | 6.9 / 5.7 | 3 of 3 / 3 of 3 |

Each value is the median of three uncached requests. Slashes separate measurement blocks. The first 9B block preceded the first 4B block. The repeat ran 4B then 9B. Each runtime produced the same output IDs on every repeat for a given model. GGUF measures loopback HTTP and MLX measures in-process generation. The weights use different 4-bit encodings. The variation between the 4B blocks makes a speed ranking of 4B and 9B unreliable on this active machine.

In the first 9B run, a 512-token document took 7.84 s to first token and decoded at 7.18 tok/s. MLX reported a 5.79 GB peak allocation. This demonstrates that the larger model executes locally through MLX. Native Mojo/GGUF coverage here is the 4B checkpoint through 8K on Metal. [GGUF short requests](gguf-short.json) · [GGUF repeat](gguf-repeat.json) · [MLX 0.8B](mlx-0.8b.json) · [MLX 9B](mlx-9b.json) · [MLX 9B repeat](mlx-9b-repeat.json)

![Single-request timings for larger and smaller local Qwen models](local-capacity.png)

## Methods

Two experiments address different parts of a request. Prefix reuse skips prompt tokens whose state the server still holds. N-gram lookup proposes a continuation from token sequences already seen in the request. The target model verifies those proposals. Neither experiment requires a separate model or an MTP head.

The primary experiment uses Qwen3.5-4B Q4_K_M, 4 host threads, full Metal offload, flash attention and one serving slot on a 32 GiB Apple M4. At 18:02 EST on December 14, 2026, the machine was on AC with Low Power Mode active and 12.8 GiB of system swap in use. The reference uses the pristine Unsloth llama.cpp build at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. The project and reference use the same Metal kernels. [Host, corpus, weights and executable fingerprints](environment.json)

Each of eight rounds uses a different 512-token prompt containing an archive excerpt, generates 24 tokens, then appends those generated IDs and a follow-up question and generates another 24. All four build/cache combinations start a fresh server, receive the same unrelated warmup and run serially. Their order rotates in a four-round counterbalanced sequence, repeated twice. The client measures each complete response over a Unix socket. Server counters separately record tokens evaluated and reused, prompt time and generation time. Startup and tokenization are outside these timings. The saved IDs and input hashes identify any variation between settings.

Ratios compare the same prompt in the same round. The interval resamples the eight paired ratios with replacement 10,000 times using a fixed seed and reports the 2.5th and 97.5th percentiles of the resampled medians. It describes the observed cases on this machine. The 128- and 2,048-token prefixes, 4B CPU and 0.8B Metal use one four-way comparison apiece. [Prefix benchmark](../../experiments/prefix_study.py)

The lookup experiment uses two fixed prompts. One asks the 4B model to continue a verbatim copy. The other asks for new prose on a related topic. Both generate exactly 64 tokens per request with prompt caching disabled. The lookups match four tokens and can propose eight at a time. Build and decoder order rotate, and request order reverses on alternate rounds. Repetitions measure timing variability on those two texts. [Lookup benchmark](../../experiments/ngram_study.py)

## Reproduction

Use the pinned project and pristine binaries from the [build instructions](../../README.md). Use a Python environment with NumPy, Matplotlib, Pillow and MLX-LM for the plots, chat and MLX checks. The study runs one inference server at a time. Run the following from the repository root with the model files already present. The MLX runs take local model directories. Substitute the path to the cached 9B snapshot on your Mac.

```sh
python3 experiments/prefix_study.py --output .cache/repeat-serving
python3 experiments/prefix_study.py --verify-state-only --output .cache/repeat-serving
python3 experiments/ngram_study.py --output .cache/repeat-serving/ngram
python3 experiments/qwen_checkpoint.py Qwen3.5-4B-Q4_K_M.gguf --device MTL0 --context 8192 --output .cache/repeat-serving/extended-context
python3 experiments/mac_sessions.py --model Qwen/Qwen3.5-4B --cache-prompt --output .cache/repeat-serving/sessions
python3 experiments/verify_prompt_modes.py --output .cache/repeat-serving/launcher.json
python3 experiments/mlx_capacity.py .cache/models/mlx-4bit --output .cache/repeat-serving/mlx-0.8b.json
python3 experiments/mlx_capacity.py /path/to/local/9B-snapshot --output .cache/repeat-serving/mlx-9b.json
python3 experiments/local_speed.py Qwen/Qwen3.5-4B Qwen/Qwen3.5-0.8B --output .cache/repeat-serving/gguf-short.json
python3 experiments/local_speed.py Qwen/Qwen3.5-4B --output .cache/repeat-serving/gguf-repeat.json
python3 experiments/mlx_capacity.py /path/to/local/9B-snapshot --output .cache/repeat-serving/mlx-9b-repeat.json
python3 experiments/prefix_figures.py --output .cache/repeat-serving
```
