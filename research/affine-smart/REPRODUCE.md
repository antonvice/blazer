# Adaptive MTP on the M4

The current CLI uses the [long-context worker](../affine-long/REPRODUCE.md). The commands here describe the earlier 1,024-token experiments. To run their delayed-calibration binary directly, use `LAB_MLX=.cache/bench001/mlx4 .cache/affine-smart/late/worker "$PWD" "Explain leaves" 32`.

## Build

Use the [4-bit MLX setup and pinned BF16 draft head](../affine-mtp/REPRODUCE.md). The original MTP worker and ordinary tiled worker stay available. Both stock MLX-LM and the local worker read the same group-64 safetensors. The extra block uses the target's embedding and output weights.

```bash
set -eu
a=research/affine-smart
d=.cache/affine-smart
bash "$a/build.sh"
bash "$a/build.sh" late
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o .cache/native/blazer
./blazer mlx --mtp-adaptive "Explain why leaves change color." 256
```

## Implementation

The CLI selects the delayed-calibration build. The initial build is retained for comparisons. The [Mojo GPU kernels](../../experiments/affine_smart.mojo) extend the [original two-token verifier](../affine-mtp/README.md). The [Metal helpers](../../experiments/affine_smart.metal) preserve the existing Qwen3.5 nonlinearities and normalization order. The host uses the [same greedy target](worker.patch) whether speculation is active or off.

- **Recurrent state.** One SIMD group owns a delta state row. It reads the initial values once and computes both updates in order in registers. It writes the state after the first token and the candidate state after the second. Convolution uses the same two destinations. A successful draft swaps the buffer handles. A rejection leaves the first destination active. This removes 24 copy dispatches of 2.125 MiB each per verification. Both destinations still require storage.
- **Draft vocabulary.** The [shortlist](../../experiments/affine_smart.h) includes the first 32,768 IDs and the two stops. [Mojo script selection](../../experiments/smart_mtp.mojo) adds prompt IDs first, then up to 8,192 extra rows in total from the prompt and its dominant script. Newly emitted IDs join the list. Only IDs are stored. The GPU gathers those rows directly from the packed weights. A compact argmax returns a target ID. The target verifies both positions against all 248,320 rows.
- **Shutdown.** The initial version measures immediately and the CLI waits for 16 verification passes. Three ordinary decode steps establish the median local cost of a token. The draft cache is primed separately. The [Mojo decision](../../experiments/affine_policy.mojo) prices each eight-pass window including proposals and verification. The number of committed tokens is eight plus the hits. If a window costs over 108% of the estimated ordinary time, it counts as a warning. Two consecutive warnings or a single overpriced window with at most two hits switch the rest of the request to ordinary decode. A good window clears the warning. A new request clears every timer and decision. The three-step baseline can be noisy under changing system load.

## Correctness and isolated costs

```bash
clang++ -std=c++20 "$a/policy.cpp" "$d"/{smart_mtp,affine_policy}.o -o "$d/policy"
"$d/policy"
clang++ -std=c++20 -O3 -fobjc-arc "$a/state.mm" -framework Metal -framework Foundation -o "$d/state"
"$d/state"
bash "$a/build.sh" replay
"$d/replay"
node "$a/edges.mjs"
bash "$a/build.sh" probe
"$d/probe"
```

The [state test](state.mm) compares two steps from nonzero deterministic initial states. The [whole-model replay](../affine-mtp/replay.mm) forces eight acceptances and eight rejections against ordinary single-token evaluation. It compares both complete logit rows, normalized hidden rows and all committed recurrent, convolution and active attention cache bytes. The [boundary suite](edges.mjs) compares outputs and errors with the original worker in separate processes.

The [GPU probe](probe.mm) runs the original copy and new state updates across 24 layers, and the full and compact draft vocabulary projections on the same 4-bit weights. It alternates AB and BA for 20 timed pairs per case after one untimed check. The compact projection is checked against corresponding full-head logits and their restricted argmax. Inputs are deterministic synthetic activations. The timer measures GPU command duration. A smaller vocabulary can change draft accuracy, so these kernel timings alone cannot establish total request savings.

## Fresh real chats

```bash
mkdir -p "$d/inputs"
for i in {2000..3900..100}; do
  curl -fsS "https://datasets-server.huggingface.co/rows?dataset=OpenAssistant%2Foasst1&config=default&split=train&offset=$i&length=100" -o "$d/inputs/$i.json"
done
node "$a/inputs.mjs"
out=$(mktemp -d "$d/run-XXXXXX")
bash "$a/trial.sh" "$out" --extend
bash "$a/build.sh" check
node "$a/check.mjs" "$out"
"$d/probe" > "$out/probe.jsonl"
node "$a/analyze.mjs" "$out"
node "$a/plot.mjs" "$out"
```

The [selector](inputs.mjs) checks the [frozen manifest](sources.json) and regenerates the private local prompt cache. It sorts reviewed, nonsynthetic [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) train opening messages of 96–400 characters by a salted ID hash. It excludes deleted rows, markup, repeated text and IDs or text hashes in earlier research source manifests. Unseen refers only to this benchmark history. Each prompt gets the Qwen user and empty-thinking template without an extra instruction to lengthen the reply.

The [runner](run.mjs) assigns 128, 256 and 512 caps in rotation, alternates worker order and rotates the prompts inside each block. Each process gets one excluded 12-token warmup, then fresh conversations. The next process starts after exit. Each cap has ten initial prompts and ten reserves. A pair is eligible if both engines generate at least 128 tokens. Natural early stops are retained in the archive. The next reserve at that cap is used only to fill a missing long pair. Speed never affects selection. Reusing the same output directory resumes only at full process boundaries and validates existing prompt IDs against the manifest.

The first six valid pairs were measured before a pause during high machine load. We chose the extension before seeing the new timings. With `--extend`, the runner first completes ten pairs per cap, then continues in the same reserved prompt order until there are twelve per cap. The primary comparison uses the 30 qualifying pairs after the two pre-pause blocks. The original 30 qualifying pairs, the first 30 assigned prompts with early stops, and all excluded lengths remain in [stats.json](stats.json). The two 30-pair summaries overlap by 24 prompts. Without the flag the script measures ten per cap and scores the whole session.

The [policy check](check.mjs) uses the first three post-pause prompts in a [test-only worker](check.patch). Each prompt runs with speculation disabled, the measured policy, and no shutdown after the same three calibration steps. It rotates the order of those modes. Every output ID must match the recorded adaptive run. This is a diagnostic separate from the comparison with stock MLX.

Stock uses MLX 0.32.4 and unmodified MLX-LM 0.32.2 through the [streaming adapter](../v0.01/mlx_worker.py). Each worker measures tokenization through completion. Model loading, process overhead, warmup and JSON serialization are excluded. Throughput divides generated tokens after the first by seconds after the first token. Time to first token is measured inside the worker. The CLI prints the finished answer. Use matched output lengths for completion time comparisons. Responses can differ in content.

The tail-cost diagnostic uses replies that reached the requested cap, had one prefill chunk, and switched to ordinary decoding. Subtract the initial three ordinary steps, draft and verification times from elapsed decode time. Divide by the remaining token count. This estimate includes residual host work. The reported intervals resample complete launch blocks with replacement 10,000 times, taking the 2.5th and 97.5th percentiles of the paired median. They describe variation on this machine.

To rescore archived data, run `node research/affine-smart/analyze.mjs` and `node research/affine-smart/plot.mjs`. They require Node with Map.groupBy and librsvg for PNGs. No model or GPU is needed to rescore.

## Delayed calibration and memory checks

The follow-up uses a disjoint [source manifest](late/sources.json) on OpenAssistant train pages 4000–5999. The first three prompts in that manifest were part of an [interrupted batch](late/interrupted/chats.jsonl) when the Mac became busy. The single-prompt run skips those three IDs and begins with new inputs. Every launch checks macOS memory pressure and waits 15 seconds between checks when the pressure level is elevated. It loads one worker, performs the usual short warmup and measures one chat. It waits for exit and checks again before the next launch. The output stores pressure before and after each process and time spent waiting outside the measurement. This reduces the number of requests per process. Both workers already generate one sequence at a time, so the model allocation required while active is unchanged.

```bash
mkdir -p "$d/late/inputs"
for i in {4000..5900..100}; do
  curl -fsS "https://datasets-server.huggingface.co/rows?dataset=OpenAssistant%2Foasst1&config=default&split=train&offset=$i&length=100" -o "$d/late/inputs/$i.json"
done
node "$a/inputs.mjs" --late
bash "$a/build.sh" late
out=$(mktemp -d "$d/late/run-XXXXXX")
cp "$a/late/sources.json" "$out/"
bash "$a/trial.sh" "$out" --late-single
node "$a/analyze.mjs" "$out"
node "$a/plot.mjs" "$out"
```

Use `bash research/affine-smart/build.sh latecheck` followed by `node research/affine-smart/check.mjs .cache/affine-smart late` to rerun the three policy controls on the original block 2 prompts. This diagnostic reads the original timing archive from the first run directory and writes only the control results under its `late` directory.
