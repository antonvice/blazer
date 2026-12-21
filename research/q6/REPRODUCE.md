# Reproduce the Q6_K and first-text study

Run from the repository root on the M4. This experiment keeps the CLI and installed libraries unchanged. See [native setup](../../README.md#build-and-reproduce-on-the-mac), [the 4B models and MAX](../4b-conversation/REPORT.md#reproduce-locally) and [the compact draft graph](../traffic/REPRODUCE.md). The local inputs include the pinned Release objects and sources, both Q4_K_M files, the BF16 GGUF and original BF16 safetensors. MAX 26.7.0 provides the Mojo 1.2.0 GPU compiler at `.cache/max/bin/mojo`. Metal compilation requires `xcrun metallib`. The experiment uses Node 26, Bash, jq and librsvg. Work in a new directory. Libraries refer to their own absolute Metal paths.

If the previous overlays are missing, use the matching native build and prepare them once.

```sh
mkdir -p .cache/traffic
node experiments/build_shortlist.mjs .cache/traffic/kv catchup
bash experiments/build_gdn_prefill.sh gdn-groups
```

Run serially with ports 18978 and 18982–18986 available on loopback. Close other GPU workloads if possible. The four-server blocks use substantial unified memory. Keep the same shell for all steps.

```sh
set -eu
b=.cache/recheck-q6
mkdir "$b" "$b/results"
export KV_DIR="$PWD/.cache/traffic/kv" STAGE_DIR="$PWD/$b/server"
node experiments/build_m4_probes.mjs "$b/server" early
node experiments/build_snapshots.mjs "$b/trace" traffic
bash experiments/q6_bench.sh "$b/screen"
bash experiments/inline_parity.sh "$b/check" "$b/screen/metal" "$b/trace" q6
node experiments/inline_parity.mjs "$b/check" "$b/results/parity.json" q6
```

The screen uses saved stock tokens from [four requests](../4b-draft/requests.jsonl). The stock capture must reproduce all three greedy choices. Each candidate runs in the existing ggml command encoder on the original packed weights. The harness fills the output with nonfinite values before checking the first execution, verifies every score and times warmed, synchronized graphs without trace logging. The confirmation step runs only stock and `four` on the three remaining inputs.

```sh
export LLAMA_ARG_CTX_CHECKPOINTS=0
for a in stock-bf16 max-bf16 native-bf16; do
    bash experiments/conversation.sh "$b/bf" "$a" 2 24
done
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/chat" "$b/screen/metal" q6 4 24
PROMPTS=experiments/conversation.json bash experiments/m4_crossover.sh "$b/latency" .cache/gdn-groups/metal-only latency 4 4
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$b/held" "$b/screen/metal" q6 4 32
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$b/latency2" .cache/gdn-groups/metal-only latency 4 4
for a in native-bf16 max-bf16 stock-bf16; do
    bash experiments/conversation.sh "$b/reverse" "$a" 2 24
done
PROMPTS=experiments/traffic_prompts.json bash experiments/m4_crossover.sh "$b/batch128" .cache/gdn-groups/metal-only batch128 4 32
```

All Q4 modes explicitly set zero checkpoints. The BF16 runs use the environment setting on the llama.cpp servers. MAX disables prefix caching. The first server in each BF16 block renders the chat strings. Analysis requires those strings and input token IDs to match the Q4 block. The batch confirmation uses only compact MTP and its 128-token variant. Neither loads the GDN experiment.

```sh
node experiments/traffic_stats.mjs "$b" "$b/results" chat latency held latency2 batch128
node experiments/q6_stats.mjs "$b" "$b/results"
node experiments/pipeline_plot.mjs "$b/results"
for name in kernel requests first engines; do
    rsvg-convert -w 1680 "$b/results/$name.svg" -o "$b/results/$name.png"
done
```

## Try the selected kernel locally

For an untimed interactive check, use the isolated server. Point `b` to the new build or to `.cache/q6` on this test machine. The command uses the previous compact MTP library. The early-streaming probe stays off. No new CLI preset is needed.

```sh
env DYLD_LIBRARY_PATH="$PWD/$b/screen/metal:$PWD/.cache/traffic/kv" \
  LLAMA_MTP_DRAFT_VOCAB=65536 LAB_Q6=four LAB_Q6_TRACE=1 \
  .cache/native/build/bin/llama-server --host 127.0.0.1 --port 8080 \
  -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf --alias qwen4b -dev MTL0 -ngl 999 \
  -t 4 -tb 4 -c 4096 -np 1 -fa on --no-cache-prompt --ctx-checkpoints 0 \
  --offline --no-ui --reasoning off --spec-type draft-mtp --spec-draft-n-max 1 \
  --spec-draft-model .cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf
```

Send a [streamed request](../traffic/REPRODUCE.md#run-the-experimental-backend). Look for `LAB_Q6 four token_embd.weight result_output` on verification steps. Stop with Ctrl+C. Omitting `LAB_Q6` leaves the stock projection enabled. `LAB_Q6_FIRST` is reserved for the standalone screen. Keep it unset.

The shared AIR binding also has a regression test. It reuses a [two-token FFN capture](../inline/REPRODUCE.md).

```sh
node experiments/build_inline.mjs "$b/old-inline"
bash experiments/inline_test.sh "$b/old-inline" .cache/pipeline/tile2
```
