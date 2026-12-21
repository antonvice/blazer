# Reproduce the longer Qwen3.5-4B run

Use the same Apple Silicon [native and stock builds](../../README.md#build-and-reproduce-on-the-mac), [cached files](../q6/models.txt), [MAX environment](../4b-conversation/REPORT.md#reproduce-locally) and [Mojo compact KV library](../polyglot/REPRODUCE.md#set-up). This uses the pinned fork, the local Mojo compiler, Clang, Bash, Node, jq, curl and librsvg. Run from the project root. Use a fresh relative directory. Keep localhost ports 18978 and 18982–18986 free and run the GPU tests sequentially.

```sh
set -eu
b=.cache/reproduce-long50
o=$b/results
mkdir "$b" "$o"
shasum -a 256 -c results/long50/frozen.sha256
# The KV build includes cache.o, the Qwen compilation unit and llama-model.cpp.o.
if [ ! -s .cache/traffic/kv/libllama.1.dylib ]; then
  mkdir -p .cache/traffic
  node experiments/build_shortlist.mjs .cache/traffic/kv catchup
fi
node experiments/build_smart.mjs "$b/smart"
node experiments/build_smart.mjs "$b/spread" spread
node experiments/build_snapshots.mjs "$b/snap" traffic
bash experiments/long50.sh "$b/run" "$b"
node experiments/long50_stats.mjs "$b/run" "$o"
bash experiments/long50_bf.sh "$b/bf" "$o" "$b/spread"
bash experiments/handoff.sh "$b/handoff" "$o" "$b/spread" "$b/snap"
bash experiments/handoff_confirm.sh "$b/handoff" "$o" "$b/spread"
node experiments/long50_plot.mjs "$o"
for f in long50 prompts max; do
    rsvg-convert -w 1800 "$o/$f.svg" -o "$o/$f.png"
done
```

The live runs reuse the matching smart and spread libraries from `.cache/polyglot` and the snapshot server from `.cache/verify30/snap`. Rebuild all three and the KV library if the underlying native build changes. No installation is needed to run these experiments.

## What to check

- [long50.txt](../../experiments/long50.txt) has a token budget, task key and user message on each line. The four blocks contain 18, 12, 12 and 8 messages. The baseline server renders and tokenizes the non-thinking chat template once per prompt. Warmup uses another prompt.
- The Q4 driver starts three servers per block, sends requests serially and rotates through all six orders. Each engine sees the same token IDs. The [validator](../../experiments/long50_stats.mjs) checks the stream lengths, digests, task order and accounting of every proposal, accepted token and ordinary step. It recomputes the decision from the eight verification times and the median of the three target timing samples. Release precedes the policy callback on the terminal step.
- In the raw Q4 outputs, `stock-fresh-q4` is the unmodified baseline, `mtp3-smart-q4` measures at the start and `mtp3-spread-q4` interleaves measurements. The [BF16 driver](../../experiments/long50_bf.sh) uses the common smart launch configuration with the spread library. The BF16 validator checks that the sample steps actually occurred at positions 3, 6 and 9, then records the explicit spread name. It also checks that MAX echoed the supplied prompt IDs and emitted the requested number of token IDs.
- The [transfer experiment](../../experiments/handoff.sh) starts with a diagnostic run that dumps the target states and draft caches. A separate split-prompt test checks the byte offsets on multiple 128-token microbatches. The final script fixes the proposal schedule in this check. The initial [live scheduling diagnostic](split-live.json) omitted `LAB_KEEP_MTP=1` and is preserved separately. The timing screen runs one resident server at a time in opposite launch orders. The [confirmation](../../experiments/handoff_confirm.sh) runs two resident servers with one active request and reverses each prompt's order. All diagnostics and builds are kept under the run directory.
- Prompt text, timings and output samples are stored locally. `stages.json` uses the same fields and units as the [shorter run](../polyglot/REPRODUCE.md#timing-and-parity). The comparison keys `first`, `decode` and `saved` are the percentages of time to first text saved, decode rate gained and total elapsed time saved. Positive values favor the tested policy.
