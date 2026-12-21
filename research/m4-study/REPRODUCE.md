# Reproducing the M4 tests

These experiments use the existing local Mac installation. Follow the [native build instructions](../../README.md#build-and-reproduce-on-the-mac) and [BF16 and MTP preparation](../4b-conversation/REPORT.md#reproduce-locally) first. They use the pinned [llama.cpp source](../../engine/models.json), Apple Metal, Mojo 1.2.0, MAX 26.7.0, Node 26, jq, curl and the CMake Unix Makefiles from the native Release build. The C++ probes reuse those exact compiler flags, link inputs and unmodified object files. A different upstream layout can require updating the probes. No installed library or original model file is overwritten.

Use a fresh directory under the project. The Mojo dispatch test consumes the original layer capture in `.cache/ffn4`. To recreate it, run `bash experiments/ffn_metal.sh .cache/new-capture` first. Make sure there is enough memory for three concurrent local Q4 servers. They warm up separately and the client sends only one request at a time.

```sh
set -eu
d=.cache/new-m4-study
mkdir "$d"
bash experiments/build_mac_probes.sh
node experiments/build_m4_probes.mjs "$d/probe"
node experiments/build_m4_probes.mjs "$d/join" join
bash experiments/max_schedule.sh "$d/schedule" 32
bash experiments/m4_crossover.sh "$d/profile" "$d/probe" profile 3 32
bash experiments/m4_crossover.sh "$d/groups" "$d/probe" groups 3 32
bash experiments/m4_dispatch.sh "$d/gpu"
export JOIN_DIR="$PWD/$d/join"
bash experiments/m4_crossover.sh "$d/joined" "$d/probe" join 3 32
bash experiments/m4_parity.sh "$d/parity" "$d/probe" "$d/join"
PROMPTS=experiments/m4_holdout.json bash experiments/m4_crossover.sh "$d/holdout" "$d/probe" join 3 48
bash experiments/max_schedule.sh "$d/schedule" 32 --reverse
bash experiments/m4_verify.sh "$d/verify"
node experiments/m4_analyze.mjs "$d" "$d/results"
node experiments/m4_dispatch_stats.mjs "$d/gpu" "$d/results/gpu"
node experiments/m4_verify_stats.mjs "$d/verify" "$d/results/verify"
node experiments/m4_plot.mjs "$d/results"
```

To regenerate only the figures from the recorded samples, use `node experiments/m4_plot.mjs results/m4-study`. The SVGs are the originals. For PNG previews, use `rsvg-convert -w 1620 results/m4-study/dispatch.svg -o results/m4-study/dispatch.png` and repeat for each figure.

## How to read the data

* [Client rows](requests.jsonl) retain order, arm, prompt label, round, answer text, digest, length and timing. Each arm receives an excluded eight-token warm-up. The client starts a clock before the loopback request, records the first nonempty text and stops at the end of the stream. Generation rate is reported output tokens minus one divided by seconds after first text. A chunk may include several tokens. This is a client estimate.
* In each three-server comparison, the [client](../../experiments/conversation.mjs) rotates starting positions so every arm goes first, second and third once per prompt across three rounds. The order of prompts changes too. All runs use greedy sampling, prefix reuse disabled, thinking disabled, 4,096 context, one active slot and the same Q4_K_M file. Four small conversations do not cover long contexts, vision, sustained concurrency or quality beyond the answer cap.
* [Summary](summary.json) gives medians per arm. Paired percentages are medians of individual ratios minus one, expressed as percentages. Reference is the same task and round. Speed and elapsed time have opposite directions. The [analysis](../../experiments/m4_analyze.mjs) checks digests, token counts, input identity where returned, cache flags and sample completeness.
* [Stage data](stages-us.json) contain an array per arm and an array of decode steps per request. Times are microseconds. `n` is the target batch length. `accepted` is the accepted draft count or −1 on an ordinary step. `draft` measures candidate generation. `target` measures the main model from submission through its existing output synchronization. `trim` covers the final accept and sequence-trim calls on nonterminal steps. `total` spans the server update from preparation through post-decode. Other time includes sampling, scheduling and any exposed wait for draft-state updates. Asynchronous work overlaps. The trace cannot isolate the full GPU cost of rollbacks. Each request must reconcile emitted tokens and proposal and acceptance counters with the API.
* The MTP variant uses Metal's existing small-batch matrix-vector kernel on two or three aligned Q4_K/Q6_K input rows. Original minimum is four. The group-count screen uses the same experimental Metal library with four or eight SIMD groups for aligned, single-token Q4_K multiplies at widths 2,560 and 9,216. The default is two. These paths are selected only by the experiment process. [Library markers](backends.txt) document which paths were constructed.
* [GPU raw data](gpu/run-1.txt) start with the extra weight-layout preparation time in nanoseconds. Each following line holds the set number, operation ID, calls per wait, total host submission nanoseconds and total elapsed nanoseconds through the wait. IDs 0–4 correspond to a scalar write, a copy, stock, original Mojo and striped Mojo. The last line gives output length, maximum error and relative L2 error. [GPU analysis](../../experiments/m4_dispatch_stats.mjs) takes the median of 30 sets after ten warm-up sets per launch, then medians across six launches. Ratios are paired within set before aggregation. All 180 sets ran on the same Mac.
* The [two-position test](../../experiments/m4_verify.sh) captures two adjacent generated tokens from the saved explanation request with logits enabled for both. It records the [tensor digests](verify/tensors.sha256) and checks both greedy choices and the stock graph output. The [measurements](verify/run-1.txt) start with maximum absolute and relative L2 errors per version and token. Remaining rows give set index, version ID, calls per wait and nanoseconds through synchronization. IDs 0–4 mean stock, separate token work, shared packed bytes, shared decoded weights and deferred reduction. This is the gate/up/SwiGLU part of one layer. Each run rotates the ten combinations in a balanced order, dropping 20 warm-up sets and measuring 40. [Analysis](../../experiments/m4_verify_stats.mjs) pairs samples within each set and aggregates the same way as the dispatch test. Use `--pilot` or `--intermediate` only for the earlier three- or four-version raw files. The default expects all five versions.
* [State comparison](parity.json) uses the [release probe](../../experiments/release_probe.cpp) with 240 input tokens and a 16-token greedy budget. The [corpus excerpt](parity-input.txt) preserves the original 1,920 bytes from the README used to fill the middle of the prompt. The first and final snapshots include SHA-256 of the full float32 logits vector and of the backend's serialized partial sequence state. The two group-size variants and the joined projection use a stock comparison, while MTP is checked separately by answer and draft counts.
