# Using Mojo inside the M4 Metal backend

## Run the local build

The current checkout already contains the two experimental libraries. The [native Mojo CLI](../../engine/cli.mojo) selects one through the child process's library path. No flag means the existing native backend. Use the pinned default Qwen3.5-4B Q4_K_M on Metal, no lookup drafting and at most one draft token.

```sh
./qwen run --mojo-ffn --tokens 48 "How can I make coffee without a filter?"
./qwen serve --mojo-ffn --port 8080
```

For the tested MTP configuration, stop the previous server and run the following command. Passing the head explicitly selects the Q4_K_M head used here. The CLI's existing `--mtp` default head is BF16.

```sh
./qwen serve --mojo-ffn --mtp-model .cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf --port 8080
```

Send a request from another terminal. The server is loopback only. Use Ctrl+C when done.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Why do clouds float?"}],"temperature":0,"cache_prompt":false,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

Look for `LAB_AIR dispatch` in stderr. Set `LAB_AIR_TRACE=1` before launching to log every dispatch. Unsupported tensor layouts, missing candidates within a graph and device pipeline failures use the existing ggml operations. Missing files at launch are an error with the explicit flag. For plain chat without the experiment use `./qwen serve --port 8080`.

## Rebuild

Use the [pinned native prerequisites](../../README.md#build-and-reproduce-on-the-mac), the [MTP preparation](../4b-conversation/REPORT.md#reproduce-locally), Mojo 1.2.0 build `2016d0cd`, the full Xcode Metal tools, Node 26, jq and curl. The build uses the CMake Unix Makefiles and objects from the native Release configuration. Paths are relative to the checkout root. Each library build takes a **new** directory and binds its absolute metallib path at compile time. The CLI expects the two names below. Keep existing directories in place for the current build and use fresh directories for a separate experiment.

```sh
WITH_REFERENCE=1 ./engine/build.sh --native
mkdir -p .cache/inline
node experiments/build_inline.mjs .cache/inline/pair
node experiments/build_inline.mjs .cache/inline/single single
```

The [build script](../../experiments/build_inline.mjs) uses Mojo's `--emit air`, then links the one generated kernel with [Apple's metallib tool](https://developer.apple.com/library/archive/documentation/Miscellaneous/Conceptual/MetalProgrammingGuide/Dev-Technique/Dev-Technique.html). It changes only the copies of the Metal backend under the output path. The [argument binding](../../experiments/inline_device.inc) depends on the compiler's AIR representation. If changing compilers, inspect the generated AIR with `llvm-dis` and verify the four device-pointer loads before attempting the tests.

## Reproduce the tests

Create a fresh folder. The timing runner uses ports 18982–18984, the state comparison uses 18986 and the CLI check uses 18987. Tests need room for three local resident servers. The measured trials were run serially on one M4. The stock reference is the unmodified pinned Unsloth llama.cpp build. The profiled MTP references use the same existing native graph and stage timers.

```sh
set -eu
b=.cache/recheck-inline
mkdir "$b"
pair=.cache/inline/pair
single=.cache/inline/single
node experiments/build_m4_probes.mjs "$b/timer"
export STAGE_DIR="$PWD/$b/timer/stages"
node experiments/build_snapshots.mjs "$b/snap"
bash experiments/m4_verify.sh "$b/capture" --tile
bash experiments/inline_test.sh "$pair" "$b/capture" 2
bash experiments/inline_test.sh "$single" "$b/capture" 0
bash experiments/inline_parity.sh "$b/states" "$pair" "$b/snap"
mkdir "$b/results"
node experiments/inline_parity.mjs "$b/states" "$b/results/parity.json"
bash experiments/inline_cli.sh "$b/cli"

PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/chat" "$pair" inline 3 24
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$b/held" "$pair" inline 3 32
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/chat1" "$single" single 3 24
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$b/held1" "$single" single 3 32
node experiments/inline_stats.mjs "$b" "$b/results" chat held chat1 held1
node experiments/pipeline_plot.mjs "$b/results"
```

The [graph check](../../experiments/inline_check.cpp) tests one input, two inputs with a required intermediate output and two ordinary inputs. Columns give case number, number of values, peak absolute error and relative L2 error. The shell test checks which one of these cases used Mojo.

The [snapshot probe](../../experiments/inline_snapshot.inc) reads both target output rows at the first accepted and first rejected proposal, after the server has trimmed the retained prefix. The state uses the pinned backend's partial serialization for a single sequence with recurrent replay enabled. The [comparison](../../experiments/inline_parity.mjs) validates the metadata and computes errors over all 24 convolution rows, 24 state rows and 72 replay buffers, including the storage reserved for pending tokens. Local binary snapshots stay in the test directory. [Parity results](parity.json) include their hashes. No snapshot I/O is present in timed runs.

The [analysis](../../experiments/inline_stats.mjs) checks arm order, usage, cache counts, timing arithmetic, answer hashes, per-step MTP decisions and layer logs. [Raw stages](stages-us.json) exclude warm-up and prefill. Each row records target batch size, accepted draft count (−1 for an ordinary step) and microseconds for drafting, the target pass through synchronization, final accept/trim calls and total step. The median per-request verification time includes only two-position target passes. Timers can include previously queued device work.

For plots alone use `node experiments/pipeline_plot.mjs results/inline` and render each SVG with `rsvg-convert -w 1680 results/inline/requests.svg -o results/inline/requests.png`, repeating for `verification`. The [checksums](sha256.txt) refer to the original checkout, including its local build outputs.
