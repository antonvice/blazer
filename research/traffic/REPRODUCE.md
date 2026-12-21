# Reproducing the M4 prompt and memory experiments

## Run the experimental backend

The local CLI and the tested library are already built. Run from the repository root. The two flags are independent. `--fresh` disables context checkpoints and sets the server's prompt reuse default to off. A client can still request reuse. Leave it out for continuing conversations. `--mtp-compact` selects one-token speculation, the local Q4_K_M sidecar, the 65,536-row draft shortlist with fallback, and the Mojo cache graph. The target uses the full vocabulary throughout.

```sh
./qwen run --fresh --mtp-compact --tokens 64 "Why do clouds float?"
./qwen serve --fresh --mtp-compact --port 8080
```

From another terminal, try a streaming chat. Stop the server with Ctrl+C.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is a good dinner with rice and eggs?"}],"temperature":0,"cache_prompt":false,"max_tokens":64,"stream":true,"chat_template_kwargs":{"enable_thinking":false}}'
```

Only the default Qwen3.5-4B Q4_K_M target on Metal is supported by this experimental CLI preset. It cannot be combined with another head, a wider draft, lookup drafting or the inline FFN library. The ordinary CLI, `--mtp` and `--mojo-ffn` retain their old choices. For the same full Q4_K_M head without the new graph use `--mtp-model .cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf`.

## Build from scratch

Use the [native build prerequisites](../../README.md#build-and-reproduce-on-the-mac) and the [matching 4B sidecar instructions](../4b-conversation/REPORT.md#reproduce-locally). The test uses the pinned Release build with CMake Unix Makefiles, Node 26, curl, jq, librsvg and the two existing Mojo tools. The normal CLI and graph build use `.cache/mojo/bin/mojo`. The separate GPU streaming benchmark uses `.cache/max/bin/mojo`. All build and test destinations must be new directories. Keep the tested libraries intact if using existing builds. Rebuild the overlays when changing the underlying native build.

```sh
WITH_REFERENCE=1 ./engine/build.sh --native
mkdir -p .cache/traffic
node experiments/build_shortlist.mjs .cache/traffic/kv catchup
```

The [overlay builder](../../experiments/build_shortlist.mjs) links an isolated libllama with the existing native objects and the [Mojo graph](../../experiments/mtp_catchup.mojo). No changes are made to the backend source checkout or stock library. The server emits `LAB_SHORTLIST` when it recognizes eligible storage. `LAB_CATCHUP` marks a cache-only graph build, which can be reused. The graph trace verifies actual vocabulary dimensions. The fallback may use the full head on individual requests.

## Measurements and checks

Use a new working folder. Run serially on the Mac, with ports 18982–18985 for timing and 18986–18987 for diagnostics. Four warmed servers use significant unified memory. These commands assume the public CLI library was already built as above.

```sh
set -eu
b=.cache/recheck-traffic
mkdir "$b" "$b/results"
export KV_DIR="$PWD/.cache/traffic/kv"
node experiments/build_shortlist.mjs "$b/head"
node experiments/build_m4_probes.mjs "$b/probe"
node experiments/build_snapshots.mjs "$b/trace" traffic
export STAGE_DIR="$PWD/$b/probe/stages"
.cache/max/bin/mojo build --target-accelerator=apple-m4 -O3 experiments/traffic_read.mojo -o "$b/read"

PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/chat" "$b/head" prefill 4 24
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$b/held" "$b/head" traffic 4 24
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/final" "$b/head" catchup 4 24
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$b/repeat" "$b/head" catchup 4 32
PROMPTS=experiments/traffic_prompts.json bash experiments/m4_crossover.sh "$b/live" "$KV_DIR" public 2 64
node experiments/traffic_stats.mjs "$b" "$b/results" chat held final repeat live

bash experiments/inline_parity.sh "$b/check" "$b/head" "$b/trace" traffic
for variant in fresh short kv
do
    node experiments/inline_parity.mjs "$b/check" "$b/results/$variant.json" "$variant"
done
"$b/read" > "$b/first.txt"
"$b/read" > "$b/check/read.txt"
node experiments/traffic_bytes.mjs "$b/check" "$b/results" "$b/first.txt"
bash experiments/traffic_cli.sh "$b/public"
cp "$b/public/cli.json" "$b/results/cli.json"
node experiments/pipeline_plot.mjs "$b/results"
for chart in weights requests stages
do
    rsvg-convert -w 1680 "$b/results/$chart.svg" -o "$b/results/$chart.png"
done
```

The CLI smoke check compares the same responses through the public server. The diagnostic process records all target hidden rows and graph shapes, both target logits at the first acceptance and first rejection, the retained target recurrent state, and each serialized draft cache. These operations synchronize the GPU and are excluded from the timing binaries.

The [summary](summary.json) stores paired percent changes in request order. [Requests](requests.jsonl) include the text, digest, client timings and draft decisions. The [stage arrays](stages.json) include the warm-up group first, followed by requests for each arm in chronological order. Each step records the prompt flag, row count, accepted drafts (−1 outside verification), draft time, synchronized target time, trim time and total time in microseconds. A zero target time on an asynchronous prompt fragment means the wait occurred elsewhere. Sum the complete prompt stages for the prompt measurement.

Graph records in [kv.json](kv.json) use rows, active quantized matrix count, logical matrix bytes, FFN bytes, vocabulary matrix bytes and vocabulary rows. The raw read trials in [bandwidth.json](bandwidth.json) use round, input bytes, passes per synchronization, elapsed nanoseconds and process number. Re-render all figures without model execution using `node experiments/pipeline_plot.mjs results/traffic` and the SVG conversion above.
