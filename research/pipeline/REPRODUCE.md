# Reproducing the GPU feedback study on the M4

## Try the experimental server

Use the project root, the [native build prerequisites](../../README.md#build-and-reproduce-on-the-mac) and the pinned `.cache/models/Qwen3.5-4B-Q4_K_M.gguf`. The existing test build in this checkout is `.cache/pipeline/release`. To make a new one, start with an unused output directory.

```sh
WITH_REFERENCE=1 ./engine/build.sh --native
node experiments/build_pipeline.mjs .cache/qwen-pipeline all
LAB_PIPE_TRACE=1 bash experiments/pipeline_serve.sh .cache/qwen-pipeline 18985
```

The launcher sets a library path for this process only. It serves one slot on localhost, with the token embedding on Metal, a 4,096-token context and no prompt reuse. Stop with Ctrl+C. From a second terminal try the chat endpoint.

```sh
curl -sS http://127.0.0.1:18985/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4b","messages":[{"role":"user","content":"How do I make coffee without a filter?"}],"chat_template_kwargs":{"enable_thinking":false},"temperature":0,"cache_prompt":false,"max_tokens":32}'
```

The timing client uses `/v1/completions` with [pre-rendered prompts](inputs.json) so that every build processes the same text. Check the terminal for `LAB_GPU_GREEDY`, `LAB_SNAPSHOT`, `LAB_EMPTY_VIEW` and `LAB_PIPE_PAIR`. An `early=1` marker means the server returned from submitting the next position before the command copying the previous selected ID completed. It does not time the duration of overlap. Temperature sampling and logit bias bypass paired feedback. The launcher is intended only for this pinned single-device test.

## Repeat the experiments

The scripts expect the pinned Release build with Unix Makefiles, Apple clang, Node 26, jq, curl and the [Mojo GPU environment and Q4_K_M MTP head](../4b-conversation/REPORT.md#reproduce-locally). The server comparisons keep three models loaded on ports 18982–18984 and run one request at a time. Session checks use port 18985. Stop any earlier demo first. Use fresh directories. No Python is used in the benchmark driver or server.

```sh
set -eu
b=.cache/recheck-pipeline
mkdir "$b"
node experiments/build_pipeline.mjs "$b/base"
node experiments/build_pipeline.mjs "$b/snapshot" snapshot
node experiments/build_pipeline.mjs "$b/release" all
for lib in "$b"/base/*.dylib; do
    ln -s "../base/$(basename "$lib")" "$b/snapshot/$(basename "$lib")"
done

clang++ -O3 -std=c++17 -I.cache/llama-src/ggml/include experiments/pipeline_ties.cpp \
    -L.cache/native/build/bin -lggml -lggml-base -Wl,-rpath,"$PWD/.cache/native/build/bin" -o "$b/ties"
DYLD_LIBRARY_PATH="$PWD/$b/release" "$b/ties" > "$b/ties.txt"
cmp "$b/ties.txt" results/pipeline/ties.txt

export LAB_PIPE_TRACE=1
unset PROMPTS
bash experiments/m4_crossover.sh "$b/sample" "$b/base" sample 3 24
bash experiments/m4_crossover.sh "$b/pipe" "$b/base" pipe 3 24
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$b/validate" "$b/base" validate 3 32
bash experiments/m4_crossover.sh "$b/speculate" "$b/base" speculate 3 24
PROMPTS=experiments/pipeline_prompts.json bash experiments/m4_crossover.sh "$b/final" "$b/snapshot" validate 3 32
PROMPTS=experiments/pipeline_prompts.json bash experiments/m4_crossover.sh "$b/overlap" "$b/release" validate 3 32
bash experiments/m4_crossover.sh "$b/longer" "$b/release" validate 3 64
node experiments/pipeline_checks.mjs "$b/release" "$b" "$b/checks"
bash experiments/m4_verify.sh "$b/tile" --tile
mkdir "$b/repeat"
for name in capture.json compiler.txt tensors.sha256; do
    ln -s "../tile/$name" "$b/repeat/$name"
done
for i in 1 2 3 4 5 6; do
    "$b/tile/verify" "$PWD/$b/tile" --tile > "$b/repeat/run-$i.txt" 2>"$b/repeat/run-$i.log"
done

node experiments/pipeline_stats.mjs "$b" "$b/results"
node experiments/m4_verify_stats.mjs "$b/tile" "$b/results/tile" --tile
node experiments/m4_verify_stats.mjs "$b/repeat" "$b/results/repeat" --tile
node experiments/pipeline_plot.mjs "$b/results"
```

* The [build helper](../../experiments/m4_build.mjs) reuses the native build's exact flags and unmodified objects. The [overlay](../../experiments/build_pipeline.mjs) checks for unique source anchors in the pinned revision. Rebuild it after changes to the native sources or compiler. The build without a mode uses the original scheduler. `snapshot` builds just the scheduler change for CPU input lifetime. `all` also skips the empty recurrent view and includes the server and Metal libraries.
* These commands use the final sources throughout. During development the first sampling build had only the greedy changes. The first feedback build logged readiness at input binding. Later builds moved that check after submission. The two 32-token scheduler runs included an unused batched input callback that never issued a copy. It was removed for the clean build. The first six timing blocks record development history. The 64-token run uses the one-command build.
* The [request validator](../../experiments/pipeline_stats.mjs) checks completed streams, caps, cache flags, digest integrity, matched tasks, rotation, path markers and positions for every pair. The first three pair markers belong to warm-up. The summary counts output mismatches separately from timing wins. These benchmarks use the recorded caps. A model that ends earlier requires a fresh analysis of equal-length work.
* The [Mojo benchmark](../../experiments/m4_verify.mojo) reads original Q4_K weights. Each [raw run](tile/run-1.txt) starts with checks of maximum absolute and relative L2 error per variant and position. The remaining rows give set, variant, calls per synchronization and elapsed nanoseconds. IDs 0 through 4 denote stock, two rows, high-nibble scaling, previous Mojo, and both changes. The [analysis](../../experiments/m4_verify_stats.mjs) reports time per operation and pairs ratios within each set before taking medians within each process and across processes. The six processes ran on one Mac.
* To redraw from the published numbers, run `node experiments/pipeline_plot.mjs results/pipeline`. Render the SVGs with `rsvg-convert -w 1680 results/pipeline/requests.svg -o results/pipeline/requests.png` and repeat for `chats` and `kernel`. The [checksums](sha256.txt) include local build products and the recorded samples. The cache paths apply to the original checkout.
