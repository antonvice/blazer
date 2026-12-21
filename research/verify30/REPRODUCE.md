# Reproducing the four-position experiment on Apple M4

Use the [native and stock Release builds](../../README.md#build-and-reproduce-on-the-mac), [local MAX setup and models](../4b-conversation/REPORT.md#reproduce-locally) and [pinned model digests](../q6/models.txt). The GPU compiler is the local Mojo 1.2.0 (2016d0cd) in MAX. The scripts require Xcode Metal tools, Node 26, jq, curl and Bash. PNG export uses librsvg. All paths below are relative to the workspace root. Use a new benchmark directory and keep it in place because compiled libraries refer to absolute paths.

The tests use loopback ports 18978 and 18982–18986. Allow time for 180 long streamed requests, operator captures, calibration and snapshots. Run the blocks serially. Close other GPU jobs if possible. No network model downloads are needed with these caches.

## Setup

The existing compact graph and stage timer libraries must match the local native build. Build each once if missing. Only the timer from the `stages` subdirectory is used. The older experiment's custom Metal library is not loaded.

```sh
set -eu
b=.cache/reproduce-verify30
o="$b/results"
mkdir -p .cache/traffic .cache/m4-study
mkdir "$b" "$o"
if [ ! -s .cache/traffic/kv/libllama.1.dylib ]; then
  node experiments/build_shortlist.mjs .cache/traffic/kv catchup
fi
if [ ! -s .cache/m4-study/probe1/stages/libllama-server-impl.dylib ]; then
  node experiments/build_m4_probes.mjs .cache/m4-study/probe1
fi
node experiments/verify30_prompts.mjs "$o/prompts.json"
cmp results/verify30/prompts.json "$o/prompts.json"
shasum -a 256 -c results/verify30/frozen.sha256
```

## BF16 and prompt preparation

The unmodified stock renderer applies the Qwen template once with thinking off. Each BF16 server is warmed on an older unrelated request. The first 15 prompts run in MAX then the native engine. The next 15 run in the opposite order. No other model is loaded by the driver while a BF16 server is active. The native engine uses the BF16 target with a Q4_K_M sidecar. MAX uses original BF16 safetensors and no MTP. Per-engine partial files remain available for diagnosis on failure.

```sh
bash experiments/verify30_bf.sh "$b"
node experiments/verify30_stats.mjs "$b" "$o" bf
```

## Operator selection and numerical checks

The [operator screen](../../experiments/verify4_screen.sh) compiles eight Mojo GPU functions into an isolated Metal library. It captures four positions after each of four [old prompts](../4b-draft/requests.jsonl), checks the corresponding stock greedy choices, and rotates operators on identical tensors. The first two captures select the minimum median paired time ratio within each family. The other two compare only the selected variant and stock in alternating order. `LAB_V4_HEAD` chooses a Q6_K projection and `LAB_V4_FFN` chooses a Q4_K fused gate/up/SwiGLU. The test requires actual dispatches, checks output errors and exercises FFN fallback on short shapes and an externally required intermediate.

On four older conversations, run both operator finalists against the existing MTP path. Among candidates that preserve all 12 texts and draft acceptance patterns, choose the one with the lowest median paired four-position verification time. Test the challenger even if the best candidate loses. Keep the selection separate from the 30 new documents.

```sh
bash experiments/verify4_screen.sh "$b" "$o"
bash experiments/verify30_q4.sh "$b" "$o" calibrate
bash experiments/verify30_q4.sh "$b" "$o" parity
```

The snapshot run checks all four target logit rows after zero, one, two and three accepted proposals, recurrent replay metadata and state, the prompt activations, draft cache snapshots and accepted text. These reads occur in a separate process. The long timing run does not dump tensors.

## Q4 comparison, matrix follow-up and plots

Run the 30-prompt comparison with the original choice frozen. Then compile three additional Q6_K kernels that use the Apple 8×8 FP32 matrix instruction. The follow-up reuses only old tensor captures and short conversations, with its own selection, parity and calibration files. The first two captures have 40 rotations each, the independent check has 28 pairs per capture. This stage does not rerun or change the 30-prompt ranking.

```sh
bash experiments/verify30_q4.sh "$b" "$o" test
bash experiments/verify4_mma.sh "$b" "$o"
node experiments/verify30_plot.mjs "$o"
for f in engines pairs verification; do
  rsvg-convert -w 1800 "$o/$f.svg" -o "$o/$f.png"
done
```

The [validator](../../experiments/verify30_stats.mjs) requires 30 complete 128-token streams per engine, checks input lengths and the IDs returned by MAX, rejects cached replies, checks all engine order positions and reconciles MTP stage counts with proposal and acceptance totals. The Q4 request order cycles through all 24 permutations plus six balancing orders. Each pair appears 15 times in each direction. Prompt text and response hashes, including divergent replies, stay in the output.

Each row in `stages.json` records the prompt flag, batch size, accepted count, then draft, target, trim and total times in microseconds. The four-position measurement is the median target time per request for rows with prompt flag zero and batch size four. The [graph trace](../../experiments/traffic_graph.inc) counts logical quantized matrix input bytes, FFN bytes and vocabulary bytes. Dividing these bytes by elapsed time is a throughput proxy, not a hardware memory counter.
