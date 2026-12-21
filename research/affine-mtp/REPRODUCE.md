# Reproduce the M4 MTP comparison

Run from the project root. Use a clean LAB environment and a fresh output directory for a new trial.

## Inspect the archived run

```bash
a=research/affine-mtp
node "$a/analyze.mjs"
node "$a/plot.mjs"
```

The analysis checks prompt token digests, process intervals, six different engine orders and exact MTP vs ordinary Mojo continuations. The renderer uses Node and librsvg. The saved chat records include generated token IDs, hashed input IDs, hashed text, process boundaries, wall times, power mode and proposal counts.

## Run the engine

Use the local [v0.01 MLX conversion](../v0.01/REPRODUCE.md), [affine setup](../affine/REPRODUCE.md) and [tiled worker prerequisites](../affine-tile/README.md#reproduce). These include the M4 Metal libraries, graph object and pinned llama.cpp tokenizer. The MLX weights are the local Qwen3.5-4B BF16 conversion to group-64 affine 4-bit. Use MLX 0.32.4 and MLX-LM 0.32.2 for the stock adapter. The additional [trained BF16 MTP file](../4b-conversation/model-sha256.txt) belongs at `.cache/models/Qwen3.5-4B-MTP-BF16.gguf`. Set `LAB_MTP_HEAD` for an alternate path to the same file when invoking the CLI. The benchmark clears LAB overrides.

```bash
set -eu
a=research/affine-mtp
d=.cache/affine-mtp
bash research/affine-tile/worker.sh
bash "$a/build.sh"
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o .cache/native/blazer
./blazer mlx --mtp "Explain why the sky looks blue." 48
```

The build applies the affine, tiled and MTP patches in order to a generated worker in the local cache. The original workers and the independent stock MLX process retain their own binaries.

## Verify and time

```bash
out=$(mktemp -d "$d/run-XXXXXX")
bash "$a/build.sh" replay
"$d/replay" > "$out/replay.json"
node "$a/edges.mjs" > "$out/edges.jsonl"
bash "$a/build.sh" projections
"$d/projections" > "$out/projections.jsonl"
node "$a/inputs.mjs"
node "$a/run.mjs" "$out/chats.jsonl"
node "$a/analyze.mjs" "$out"
node "$a/plot.mjs" "$out"
```

The source selector reads the cached OpenAssistant train rows 0–1999 in pages of 100 from `.cache/uzu/decode/inputs/`. For each page the required fields are `rows[].row_idx` and `rows[].row`. Use the [OpenAssistant dataset](https://huggingface.co/datasets/OpenAssistant/oasst1) and verify each message ID and trimmed text digest against [sources.json](sources.json). The selector checks the frozen data digest. Raw prompts stay in the local cache.

The runner starts each worker with blocking process creation and collects results only after it exits. Every launch includes the same 12-token warmup, five new prompts capped at 48 tokens and two [short checks](../v0.01/checks.json) capped at 16. The initial warmup and short checks are excluded from speed measurements. Each request starts with a fresh cache. Input is the Qwen user turn followed by an empty thinking section. Tokenization, prefill, greedy generation and detokenization are timed inside each worker. Startup, IPC, process exit and JSON serialization are excluded. TTFT is time to the first generated token inside the worker. The one-shot CLI prints the completed answer.

### What gets fused

The learned block consumes the normalized target state at position i and the shared MLX embedding for token i+1. The hidden state and token are normalized separately and concatenated in embedding-first order. This follows the [Qwen3.5 MTP construction](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp). The loader reads only block 32 and uses the target's tied input and output weights. Draft attention fills its KV cache for all new positions. Only its last row needs the feed-forward network and vocabulary projection.

The Mojo `verify2` kernel unpacks a 4-bit group once and applies its scale and bias to two activation rows with separate FP32 accumulators. Each SIMD group computes four output channels. The 32 target layers each issue four projection calls and the vocabulary adds one. The recurrent convolution and delta updates remain ordered. The worker writes the first row to the active state, forks it for the second step and swaps buffers on acceptance. Rejected KV rows fall outside the valid prefix and get overwritten at the next step. A single remaining token uses the ordinary path.

[Replay](replay.mm) forces alternating matches and misses, checks both logit vectors and hidden rows against two ordinary target calls, then checks the committed convolution, delta and active attention caches. [Projection timing](projections.mm) compares 129 two-row dispatches against 129 single-stream fused dispatches on the same matrices and deterministic inputs. The control computes both rows using separate SIMD groups. One untimed check precedes 16 timed AB/BA pairs. Metal command-buffer durations exclude the rest of decoding. Neither diagnostic measures a complete request.
