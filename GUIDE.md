# Blazer 🔥 · Model and experiment guide

[Quick start](README.md#build-and-reproduce-on-the-mac) · [M4 benchmarks](README.md#m4-benchmarks) · [Research index](research/README.md)

## Local text models

Use the same Mojo entry point for a GGUF file or a directory containing an MLX-LM checkpoint. Use absolute paths or paths relative to your working directory. Add `--explain` to inspect backend selection without loading weights.

```sh
./blazer run --model /path/to/model.gguf "What causes tides?" --tokens 128
./blazer run --model /path/to/mlx-directory "What causes tides?" --tokens 128
./blazer chat --model /path/to/mlx-directory
./blazer serve --model /path/to/mlx-directory --port 8080
./blazer run --model mlx4 --explain
```

- Local GGUFs use the project's llama.cpp build and its quantization support. The model's architecture must be implemented by that build. GGUF-specific options stay on this path.
- Local MLX directories use the installed MLX-LM entry points for generation, chat and loopback serving. The model supplies its own tokenizer and quantization settings. This is the compatibility path for M4 and M5. It uses the model's context settings. Remote model code is not enabled. Install the tested version with `uv venv --python 3.13 .cache/bench001/lm` and `uv pip install --python .cache/bench001/lm/bin/python mlx-lm==0.32.2 mlx==0.32.4` if the environment is absent.
- The `mlx2` and `mlx4` aliases refer to the [pinned Qwen3.5-4B conversions](research/affine-tile/README.md) under `.cache/bench001/`. On base M4, short single requests can use the 2-bit tiled worker or the [4-bit shared Q4 and fused attention worker](research/affine-flash/REPRODUCE.md). The aliases use MLX-LM for chat, serving, other chips, missing workers and prompts that might exceed the native budget. The check conservatively counts UTF-8 bytes, template allowance and output tokens. Use the explicit directory to force MLX-LM. The direct experimental `./blazer mlx` command still requires the M4 setup.

These routes are for text. Reading a checkpoint does not guarantee correct answers or a fast custom implementation for every model and quantization.

Try `./blazer mlx "What is 17 + 26?" 32` for the experimental 4-bit Qwen3.5-4B worker. [Tiled Mojo prefill, setup and MLX comparisons](research/affine-tile/README.md).

`./blazer mlx --fused "Explain rainbows" 48` tries [fused Mojo decode and scheduling overlap](research/affine-decode/README.md). Complete chats showed no consistent speedup on the M4.

`./blazer mlx --mtp "Explain rainbows" 48` uses the trained BF16 draft head and [fused two-token verification in Mojo](research/affine-mtp/README.md). On the M4 it matched ordinary Mojo on 30/30 chats and finished sooner on 16/30. It remains opt-in.

`./blazer mlx --mtp-flash --stdin 32 < prompt.txt` opts into shared 4-bit projection tiles and fused attention beyond 16K on the M4. A 65,536-token input took 861 seconds to first token versus 1,053 for our previous path and 743 for stock MLX-LM. Peak process memory was 5.57 GB versus 13.04 GB for stock. These are single runs. [Graphs and checks](research/affine-flash/README.md) · [Build](research/affine-flash/REPRODUCE.md).

`./blazer mlx --mtp-adaptive --stdin 32 < prompt.txt` reads a UTF-8 prompt with a combined 66,560-token budget. On 65,536 input tokens, the experimental worker used 5.90 GB peak process memory versus 13.05 GB for stock MLX-LM. Stock reached the first token 252 seconds sooner in the lower-load comparison. [Length sweep, timings and limitations](research/affine-long/README.md) · [Build](research/affine-long/REPRODUCE.md).

`./blazer mlx --mtp-adaptive "Explain rainbows" 256` also accepts a prompt directly. The [earlier adaptive worker](research/affine-smart/late/README.md) gained a paired median 7.9% decode throughput over stock on 30 short prompts with long replies, falling to 0.8% at the 512-token output cap.

[v0.01 benchmark](research/v0.01/README.md) · [Portable report with graphs](research/v0.01/Qwen-M4-v0.01.html). The M4 comparison covers 30 chats on our Mirai worker, Uzu, MLX-LM and llama.cpp.

[Research archive](research/README.md) · [Mirai 4B-S versus Uzu](research/uzu/README.md) · [Qwen3.5-4B fusion experiments](research/fuse/REPORT.md) · [Reproduce the trials](research/fuse/REPRODUCE.md)

Run Qwen3.5 text and vision locally, inspect the GGUF and hardware, or expose an OpenAI-compatible chat endpoint. Mojo builds the Qwen decoder blocks and supplies CPU kernels. A pinned llama.cpp backend supplies the tokenizer, tensor storage, cache, Metal execution, vision encoder and local server.

For Mirai Qwen3.5-4B-S on Apple M4, follow the [separate setup](research/uzu/REPRODUCE.md) and run `./blazer mirai --packed "Why is the sky blue?" 32`. Packed Mojo GPU prefill and decode reduced median worker footprint from 7.05 to 1.58 GB and shortened time to first token on 28 of 30 chats. Omit `--packed` for the previous prefill path. Full-request improvement over that path remains uncertain. Both support one greedy response with a combined limit of 1,024 tokens. See the [isolated Uzu comparison](research/uzu-packed/README.md) and [engine differences](research/uzu-packed/DESIGN.md). The normal CLI and server still use GGUF.

Try `./blazer mirai --reuse "Why is the sky blue?" 256` for eight-row Mojo decode on M4. The [30-chat comparison](research/uzu-decode/README.md) found 6.9% median request time saved against stock Uzu and 3.2% against [the previous fused worker](research/uzu-ffn/README.md). Eleven chats cleared 10%. Use `--fused` for the previous four-row behavior.

Use `./blazer mirai --chat 64` for a resident 4B-S conversation with streamed output. Each turn reports how many prompt tokens were reused. Type `/reset` to clear history or `/exit` to quit. Prompt, history and reserved reply must fit 1,024 tokens. For a single request, try `./blazer mirai --prefill "Explain why the sky is blue." 64`. See the [M4 prompt study](research/uzu-prompt/README.md) for the tradeoffs.

Chat now keeps a second prompt checkpoint when rounding order changes. The experimental four-row Mojo scan stays opt-in with `LAB_SCAN=1` on M4. See the [cache tests and 30 long replies against Uzu](research/uzu-lanes/README.md).

Try `LAB_FAST_DECODE=1 ./blazer mirai --chat 64` for the experimental packed projections and early Metal submission. The [30-chat M4 comparison](research/uzu-pulse/README.md) kept the previous decoder as default.

To try submitting after layer one with the original Mojo projections, run `LAB_SUBMIT_AFTER=1 ./blazer mirai --chat 64` on M4. Use `0` for one command buffer or `2` to submit after layer two. [The isolated test](research/uzu-early/README.md) kept one buffer as the default.

## Hard thinker on Apple Silicon

Use [Muse Glimmer 1.5 30B Uncensored](https://huggingface.co/aimlapi/Muse-Glimmer-1.5-30B-Uncensored-GGUF) for harder text questions. The native CLI runs the dense IQ3_XXS model with high reasoning effort on Metal. The regular default stays at 4B.

```sh
./engine/build.sh --native
python3 engine/fetch.py --thinker
./blazer run --model thinker "What is the smallest positive integer divisible by 6, 8 and 15?"
./blazer chat --model thinker
./blazer serve --model thinker --port 8080
```

The fetcher verifies the 11.14 GB file and links it from the shared Hugging Face cache. A single run releases its memory on exit. Chat and server sessions keep it loaded until you quit. The default output limit for the thinker is 2,048 tokens, including reasoning. Use `--tokens` to change it. Avoid loading a second instance in Studio at the same time on a 32 GB Mac.

## Historical Qwen3.5 mixture of experts benchmark

The native CLI also runs [Qwen3.5-35B-A3B](research/moe/README.md). Its optional download is 16.36 GB. The default stays at 4B.

```sh
./engine/build.sh --native
python3 engine/fetch.py --moe
./blazer run --model moe "Why does ice float?" --tokens 96
./blazer chat --model moe
./blazer serve --model moe --port 8080
```

Use `--cpu-moe` to keep the routed experts on CPU and run the rest on Metal, or `--device cpu` for CPU only. The pinned Q3_K_M file has no embedded MTP head. See the [CPU and Metal parity checks](research/moe/README.md).

## Native 4B CLI on Apple Silicon

With the [build prerequisites](#build-and-reproduce-on-the-mac) and the pinned 4B GGUF in `.cache/models`, build once from this directory. The native executable uses Mojo for command handling and optional token drafting, then runs the local llama.cpp CLI or server. Both run without Python. The build uses the existing Python source locator.

```sh
./engine/build.sh --native
./blazer run "Why do retries need an idempotency key?" --tokens 128
./blazer chat
./blazer run --draft --tokens 160 "Change port 8080 to 9090. Keep everything else exactly as written. Return only the edited text.
The inventory worker listens on port 8080 and flushes pending updates every fifteen seconds."
./blazer serve --port 8080
```

The default is Qwen3.5-4B Q4_K_M on Metal with a 4,096-token context. Use `--device cpu`, `--context 8192`, or `--model /path/to/model.gguf` to override it. Use `--` before a prompt starting with a dash. In chat, use `/clear` to start over and `/exit` to quit. The server listens on loopback with one slot and prompt reuse. Stop it with Ctrl+C. From a second terminal, send a request with its own output budget.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 + 25? Reply with the number only."}],"temperature":0,"max_tokens":8}'
```

Use `--draft` for edits and verbatim extraction. Mojo finds a matching passage and stops its guesses at message boundaries or a likely field ending. Qwen verifies every token. `--stock-lookup` selects llama.cpp's built-in lookup in the same build. Ordinary generation remains the default for new writing. In the [six-round follow-up](research/4b-followup/REPORT.md), the revised draft beat built-in lookup on 23 of 24 paired requests across four copy-heavy prompts. The [earlier results](research/4b-draft/REPORT.md) describe the previous draft.

### Experimental Q5_K recurrent projection on M4

After building the native CLI and installing the [Mojo GPU toolchain](research/4b-conversation/REPORT.md#reproduce-locally), build the experimental library once. Skip the first two commands if the library is already built for this checkout.

```sh
mkdir -p .cache/step
node experiments/build_step.mjs .cache/step/metal
./blazer run --mojo-qkv --tokens 128 "How does a bicycle stay upright?"
./blazer serve --fresh --mojo-qkv --port 8080
```

`--mojo-qkv` selects a Mojo GPU kernel for the single-position recurrent input projection inside the default 4B Q4_K_M file. That matrix uses Q5_K. The [M4 study](research/step/REPORT.md) measured 2.61% median time saved on 16 public chats at 64 output tokens and 0.13% on eight new chats capped at 128. Keep the flag optional. Use it with ordinary decoding or with `--mtp-smart` after building that policy below. Other draft modes, `--mojo-ffn`, custom models and CPU mode are excluded. Kernel selection and library loading are local to the launched process.

### Multi-token prediction and conversational performance

Start with ordinary generation for chat. Use `--mtp` to try a trained draft head. The default 4B Q4_K_M has no embedded head, so `--mtp` looks for `.cache/models/Qwen3.5-4B-MTP-BF16.gguf`. With a custom `--model`, supply the matching head via `--mtp-model`, or use `--mtp` for a GGUF with an embedded head. The target verifies the drafts. Both `--mtp-model` and `--mtp-tokens` enable MTP. The default width is one. Pick either MTP or a lookup mode.

```sh
./blazer run --mtp --tokens 48 "Why do we see lightning before hearing thunder?"
./blazer serve --mtp-model .cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf --mtp-tokens 1 --port 8080
```

The [M4 prompt and bandwidth study](research/traffic/REPORT.md) adds two independent options. Use `--fresh` for unrelated requests. It skips context checkpoints and turns off prompt reuse by default on the server. Leave it off for ongoing chats. The experimental `--mtp-compact` preset uses the 4B Q4_K_M sidecar, a smaller draft vocabulary with automatic fallback, and a Mojo graph that writes only the draft keys and values when no predictions are needed. The target still verifies every proposal. See the [build and test commands](research/traffic/REPRODUCE.md).

```sh
./blazer run --fresh --mtp-compact --tokens 64 "Why do clouds float?"
./blazer serve --fresh --mtp-compact --port 8080
```

The [prompt and draft-depth study](research/prompt/REPORT.md) tests compact MTP at depths one through three. For fresh Qwen3.5-4B requests on this M4, try depth three when generation speed matters. First text was generally later. The preset still defaults to one draft token. The new GPU prefill experiments stay outside the CLI.

The [adaptive MTP and fused matrix study](research/adaptive/REPORT.md) adds `--mtp-adaptive` to run, chat and serve. It uses the compact 4B head and chooses one to three proposals based on recent verification results. Use `--mtp-tokens 2` to lower its maximum. Fixed depth three finished slightly sooner on the 12 new prompts. Both modes are experimental. Build the [required overlays](research/adaptive/REPRODUCE.md#build) first.

```sh
./blazer run --fresh --mtp-compact --mtp-tokens 3 --tokens 64 "How do I make a kite?"
./blazer serve --mtp-adaptive --port 8080
```

The [128–512 token study](research/sustained/REPORT.md) compares fixed depth three with `--mtp-cost`, an opt-in Mojo policy that combines observed draft and verification times with prediction confidence. Use the default 4B Q4_K_M on Metal and temperature zero. The maximum is three unless lowered with `--mtp-tokens`. The shared-memory GPU kernels are isolated experiments. [Build the cost policy](research/sustained/REPRODUCE.md#build-and-test-the-cli) before using it.

```sh
./blazer run --fresh --mtp-cost --tokens 256 "How can I make friends in a new city on a budget?"
./blazer serve --fresh --mtp-cost --port 8080
```

The [30-document M4 comparison](research/verify30/REPORT.md) tested four-position verification against both plain llama.cpp and stock MTP, plus MAX in a separate BF16 run. For fresh 128-token Q4 replies, `--fresh --mtp-compact --mtp-tokens 3` finished sooner than plain llama.cpp on 22/30 prompts, but delivered first text sooner on just 7/30. The new Mojo verification kernel lost to this preset and remains experimental. [See every prompt](research/verify30/pairs.png) or [reproduce the tests](research/verify30/REPRODUCE.md).

The [16-language M4 study](research/polyglot/REPORT.md) adds `--mtp-smart` for independent `run` and `serve` requests with the default 4B Q4_K_M on Metal. It enables `--fresh`, adapts the draft vocabulary and stops drafting if three guesses per pass cost too much per verified token. For the server, use temperature zero and stream to get the first text before draft setup when possible. [Build the libraries and CLI](research/polyglot/REPRODUCE.md#build-the-cli) first.

```sh
./blazer run --mtp-smart --tokens 80 "Explícame cómo se forma la niebla."
./blazer serve --mtp-smart --port 8080
```

Keep plain decoding for general use. Across 32 new prompts this option finished sooner than the previous fixed MTP preset on 20, and sooner than plain llama.cpp on 15. Plain llama.cpp delivered first text sooner on 27. [Compare the engines](research/polyglot/engines.png) and [see each prompt](research/polyglot/languages.png).

The [50-prompt follow-up](research/long50/REPORT.md) tests 128–512 generated tokens in 10 languages. Measuring ordinary decoding later in the reply beat plain llama.cpp on 25/50 requests, with 0.26% median time saved. All three Q4 paths returned the same text on all 50. The experimental schedule remains outside the CLI. [See results by length](research/long50/long50.png), [individual prompts](research/long50/prompts.png) and [10 separate BF16 conversations with MAX](research/long50/max.png).

The [ordinary decode study](research/solo/REPORT.md) traced all 498 steps after MTP stopped on a 512-token reply. A split-row Mojo Q4_K kernel cut isolated gate/up time by 4.4%. Across 16 public chats it saved 1.44% at the median against stock. No chat saved 10% at its three-run median. The default is unchanged. [Per-chat results](research/solo/chats.png) · [Profile and bandwidth](research/solo/profile.png) · [Separate BF16 test against MAX](research/solo/max.png).

The [two-token Q6_K study](research/q6/REPORT.md) compares eight Mojo GPU kernels, first-text latency, streaming requests against tuned llama.cpp and separate BF16 runs with MAX. The experimental projection remains outside the CLI. [Run the isolated server](research/q6/REPRODUCE.md#try-the-selected-kernel-locally) to test it.

See the [conversation measurements and offline setup](research/4b-conversation/REPORT.md) for the sidecar conversion, MAX Serve, the pinned llama.cpp comparison and the standalone Mojo GPU experiment. [LoopRes and Ouro](ROADMAP.md) are planned separately.

The [M4 dispatch study](research/m4-study/REPORT.md) tests MAX scheduling, MTP verification, Mojo GPU bandwidth and a combined gate/up projection. The [reproduction steps](research/m4-study/REPRODUCE.md) keep experimental libraries separate from the native CLI.

The [GPU sampling and asynchronous decode study](research/pipeline/REPORT.md) compares the experimental Metal server with stock llama.cpp and the native build on real chats. [Build and serve it locally](research/pipeline/REPRODUCE.md) to try GPU token feedback without changing the CLI defaults.

The [in-stream Mojo study](research/inline/REPORT.md) tests a Mojo GPU kernel inside ggml's Metal command encoder. With the [experimental libraries built](research/inline/REPRODUCE.md), use `./blazer run --mojo-ffn "Why do clouds float?"` or `./blazer serve --mojo-ffn --mtp-model .cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf`. The flag is opt-in for the default 4B model on M4.

The earlier lookup benchmark rotates all six orders of three lookup modes. The older MAX preflight below checks for missing dependencies. Use the conversation benchmark above for the measured BF16 comparison. Pick new output directories.

```sh
bash experiments/paired_draft.sh .cache/lookup-run
bash experiments/compare_max.sh .cache/engine-run 3
```

## Model discovery, vision and calibration

```sh
python3 engine/launch.py --prompt "What are the three primary colors of light?"
python3 engine/launch.py --explain
python3 engine/launch.py --calibrate
python3 engine/launch.py --serve
```

The default model is the pinned Qwen3.5-0.8B Q4_K_M. The local server binds to loopback on port 8080 and serves the upstream browser interface and `/v1/chat/completions`. Calibration times two greedy text workloads on eligible devices, checks every generated token against standard decoding on that device and saves the fastest eligible configuration for the tested output length. It compares CPU packing, MTP and attention settings. Repeating `--explain` reports the decision. With no matching calibration, the launcher estimates GPU memory headroom and uses backend attention selection with MTP disabled.

For fresh text requests with a tighter memory budget, add `--compact-prefill`. It uses 128-token prompt batches and keeps zero prompt rollback checkpoints. The M4 measurements cover Qwen3.5-4B Q4_K_M at 992 and 4,064 input tokens. Add `--input-tokens 992 --context 1024 --tokens 32 --explain` to see the measured latency and peak footprint. Calibration stores this policy separately. [Memory, latency and kernel comparisons](research/fresh-prefill/REPORT.md)

For the measured Qwen3.5-4B 4K Metal configuration on this M4, build the optional shader once with `experiments/build_gdn_prefill.sh gdn-groups`. With `--context 4096 --input-tokens 4064 --tokens 32`, `--explain` shows the verified eight-group kernel when the hardware, weights and binaries match. [Paired speed measurements and reproduction](research/fresh-prefill/REPORT.md)

## Models and images

```sh
python3 engine/launch.py Qwen/Qwen3.5-0.8B --image photo.jpg --prompt "Describe the image."
python3 engine/launch.py /path/to/model.gguf --device cpu --mtp off --prompt "Hello"
python3 engine/launch.py owner/gguf-repository@revision --file filename.gguf --explain
python3 engine/launch.py --serve --mmproj auto
```

The named baseline resolves to its pinned GGUF derivative. For other Hub repositories, the loader prefers a unique Q4_K_M, then a unique Q4_0, then a sole text GGUF. You can also request an exact filename. It excludes separate MTP draft files and vision projectors from automatic text-model selection. When an unpinned base repository has no GGUF, it looks through the 30 most downloaded Hub-declared GGUF quantizations, prefers the original publisher and prints the selected repository, revision and file. Passing a repository with an explicit revision confines the lookup to that repository. Sharded weights must form a complete set. Local GGUF use works offline. The `hf` CLI supplies Hub authentication and caching for downloads. Other causal GGUF families use the pinned backend's graph when available. Models without a compatible conversion still need one. For the pinned Qwen3.5-0.8B and Qwen3.5-4B checkpoints, the launcher selects and verifies the matching projector by SHA-256. Their Hub filenames are identical. For another supported vision checkpoint, supply `--mmproj /path/to/projector.gguf`.

## Build and reproduce on the Mac

Install Xcode Command Line Tools, CMake, rsync and Python 3.11 or later. Use the Hugging Face CLI for model downloads. The tested CLI version is 1.22.0 (`uv tool install huggingface_hub==1.22.0` on a fresh installation). The build reuses a matching local tree in `~/.unsloth/llama.cpp` or via `LLAMA_SRC`. On a fresh machine it fetches the pinned release source archive, verifies SHA-256 and extracts it into the project cache. Its exact commit, model revisions and weight SHA-256s are recorded in the [manifest](engine/models.json). The backend can be obtained from the [pinned source release](https://github.com/unslothai/llama.cpp/releases/tag/b13146-mix-b2e591c).

```sh
uv venv --python 3.12 .cache/mojo
uv pip install --python .cache/mojo/bin/python mojo==1.2.0
WITH_REFERENCE=1 ./engine/build.sh
python3 engine/fetch.py --all
```

`WITH_REFERENCE=1` also builds an unmodified reference binary and separate libraries. The build patches a project-owned copy under `.cache`. The build chooses Metal on Apple Silicon and checks for NVIDIA or AMD toolchains and hardware on Linux. See [device selection](README.md#choose-a-device) for overrides. The native CLI lists registered devices with `./blazer devices`. Hardware validation currently covers the M4 CPU and Metal.

To check the native device path on a new host, build with `./engine/build.sh --native` and fetch the default 4B file first. The first two checks use synthetic inventories. The last checks use the local GGUF with each available backend. Specify the GPU explicitly for the live check so a CPU fallback cannot masquerade as a GPU result.

```sh
sh experiments/test_backends.sh
.cache/mojo/bin/mojo run -I engine experiments/test_devices.mojo
bash experiments/test_local_models.sh
python3 experiments/test_v02.py
./blazer devices
./blazer run --auto --explain
# Set GPU to an ID printed by devices on this machine.
for backend in cpu "${GPU:?}"; do
    ./blazer run --device "$backend" --stats --tokens 16 "What is 17 + 26? Reply with the number only."
done
```

Expect `43` from each worker. Verify GPU activity with the host profiler and compare full responses and logits before drawing speed conclusions. The Linux footer reports peak resident set size. Dedicated GPU memory requires a separate measurement.

The correctness runner requires NumPy, and the figure generator requires Matplotlib. The optional same-host MLX comparison uses MLX LM 0.32.2 with MLX 0.32.5. Full-logit and recurrent-state captures use several GB under `.cache/validation`. To create a matching Mac benchmark environment, run the following from the project root.

```sh
uv venv --python 3.13 .cache/bench
uv pip install --python .cache/bench/bin/python numpy matplotlib mlx==0.32.5 mlx-lm==0.32.2
source .cache/bench/bin/activate
```

```sh
python3 experiments/packed_k.py
python3 experiments/operators.py
python3 experiments/validate.py
python3 experiments/throughput.py
python3 experiments/throughput.py --quant Q8_0 --recheck prefill
python3 experiments/features.py
python3 experiments/launcher.py
cmake --build .cache/stock-build --target llama-gguf-split
python3 experiments/shards.py
hf download mlx-community/Qwen3.5-0.8B-MLX-4bit --revision 5d894f8cc4ef3e6c88537bf3746ed262f549da6a --local-dir .cache/models/mlx-4bit
python3 experiments/context.py
python3 experiments/context.py --recheck
python3 experiments/report.py
```

## Where to look

- [Measured results, graphs, numerical comparisons and limitations](research/inference/REPORT.md)
- [Mojo Qwen decoder and MTP projection](engine/graph.mojo)
- [Shared RMSNorm and recurrent CPU operations](engine/cpu.mojo)
- [Packed ARM matvecs and the Q6_K rounding instruction](engine/packed_arm.mojo)
- [Backend dispatch and GGUF integration](engine/llama.patch)

## Original operator lab

Start by A/B testing individual operators, not by rewriting the runtime. The first experiment uses the same packed Q4_0 weight and Q8_0 activation block layout as ggml. It compares one-row NEON, two-row NEON and two-row handwritten AArch64 on deterministic synthetic data at Qwen3.5-0.8B shapes. Both two-row implementations reuse each input load. FP16 block scales are multiplied in FP32 and applied to the sum for that block. No model download, package install, or Unsloth modification is needed.

On Apple Silicon with Xcode Command Line Tools:
```sh
./run.sh
```

A scalar reference checks every output, including an odd-row tail. The report gives median/min/max of nine interleaved trials; input allocation and correctness checks are outside timed sections. The large vocabulary matrix is a streaming-shaped test, not a prediction of per-token inference or evidence that a specific GGUF uses Q4_0 for its vocabulary tensor. Other hosts can exercise the scalar harness only; do not compare those timings with Mac assembly.

See [kernel roadmap](research/KERNELS.md) and [results](research/README.md).

## Optional installed ggml comparison

Point `GGML_CPU_LIB` at a local arm64 ggml CPU library exporting
`ggml_vec_dot_q4_0_q8_0`. For example, on this Mac:

```sh
GGML_CPU_LIB="$HOME/.unsloth/llama.cpp/build/bin/libggml-cpu.dylib" ./run.sh
```

This loads one existing operator read-only; it does not patch the library or run a
full inference benchmark. See the measured comparison in `results/README.md`.

The second operator is bare FP32 RMSNorm. Run `./rmsnorm/run.sh` on the Mac
with the matching local ggml headers and libraries; see `results/RMSNORM.md`.

For the M4 comparison with Mojo 1.2.0, run `./mojo/run.sh` with the same ggml
installation. See the [Mojo, C/NEON and assembly results](research/MOJO.md).

## Inference research on this Mac

The accepted Qwen3.5-0.8B Q4_K_M CPU build finished the two-request workload 8.1% sooner in a six-pair confirmation, with a 63.8% lower paired peak physical footprint. The cache adds about 497 MiB on disk and takes longer to start. [Experiments, graphs and memory accounting](research/efficiency/REPORT.md)

```sh
python3 engine/launch.py --device cpu --weight-cache --prompt "Explain why the sky is blue."
```

Use the [autoresearch protocol](research/program.md) to evaluate a specific change against the last accepted build. The benchmark measures complete requests and peak physical memory, then checks full numeric outputs before promoting a candidate. A CPU run with `--weight-cache` uses a local, disk-backed copy of the native weight layout. First use writes data under `.cache/packed-weights` and later runs can share its clean memory pages. The default remains the in-memory weight pack. Metal uses the original GGUF.

## Qwen3.5-0.8B Mac release

Start with `Qwen3.5-0.8B-Q4_K_M.gguf`. The [release report](research/mac-release/REPORT.md) covers quantizations, practical context, sessions, vision and the prefill experiment. The [device table](research/mac-release/MATRIX.md) lists actual prompt latency, generation speed and physical footprint. Each tested context includes room for the output.

```sh
python3 engine/launch.py --serve
python3 engine/launch.py --context 4096 --input-tokens 4064 --tokens 32 --weight-cache --explain
python3 engine/launch.py --context 4096 --input-tokens 4064 --tokens 32 --weight-cache --serve
```

`--input-tokens` describes the expected request size when choosing a server configuration. The server keeps that configuration until restart. An exact release match checks hardware, binaries, weights, context, input length, output budget and eligible settings. For a different workload, run `--calibrate` with the same arguments and then `--explain` to see the measured alternatives. CPU release measurements use the opt-in disk weight cache. For images, supply the matching projector with `--serve --mmproj auto`.

To reproduce the characterization, first build the engine and pristine reference using the setup above, then run the following on a Mac with NumPy, Matplotlib and Pillow installed. A fresh series name preserves the shipped measurements. Full sweeps include long real prompts and may take several hours.

```sh
python3 engine/fetch.py --all-quants
./experiments/build_mac_probes.sh
python3 experiments/mac_matrix.py --series my-mac
python3 experiments/mac_matrix.py --series my-mac --recheck-sleep
python3 experiments/mac_release_report.py --series my-mac
```

The generated tables and figures for this run are in `results/mac-release/my-mac/report/`. Use `experiments/mac_sessions.py` to repeat the live chat and document checks.

## Qwen3.5-4B on the same M4

Use `Qwen/Qwen3.5-4B` for the pinned Q4_K_M checkpoint. The [4B measurements](research/checkpoints/Qwen3.5-4B-Q4_K_M/REPORT.md) compare CPU and Metal with pristine llama.cpp, then compare short HTTP requests across 4B, 0.8B and SmolLM2-135M. The 4B GGUF has no integrated MTP head.

```sh
python3 engine/launch.py Qwen/Qwen3.5-4B --context 4096 --input-tokens 4064 --tokens 32 --weight-cache --explain
python3 engine/launch.py Qwen/Qwen3.5-4B --context 4096 --input-tokens 4064 --tokens 32 --weight-cache --serve
python3 engine/launch.py Qwen/Qwen3.5-4B --context 2048 --tokens 32 --mmproj auto --image results/checkpoints/Qwen3.5-4B-Q4_K_M/receipt-7429.png --prompt "What is the order number?"
```

For clients that send an expanding chat history, start the server with prompt reuse enabled.

```sh
python3 engine/launch.py Qwen/Qwen3.5-4B --device MTL0 --context 4096 --serve --cache-prompt
```

Each request still supplies its full history. The pinned backend reuses matching token state when available. A client can force fresh evaluation with `"cache_prompt": false`. The chat response reports how many tokens were reused in `usage.prompt_tokens_details.cached_tokens`. The [M4 serving experiments](research/prefix-study/REPORT.md) compare this setting with both settings of pristine llama.cpp.

For a workload that reproduces long passages from the prompt, add `--prompt-lookup`. The target verifies up to eight proposed tokens following a four-token match. This works with the 4B GGUF that lacks an MTP head. Free-form generation was slower in the measured control. Lookup and MTP are alternative draft methods. `--calibrate --prompt-lookup` records proposals, acceptances and greedy parity in its own calibration profile.
