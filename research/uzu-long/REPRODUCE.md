# Repeating the 4B-S experiments

Use Bash from the project root, Node 26, librsvg and the [original M4 setup](../uzu/REPRODUCE.md) through model conversion. Use a scratch copy with the pinned GGUF tokenizer, native graph object, Mojo toolchains, converted checkpoint and stock Uzu 0.7.5 executable. The [input checksums](../uzu/weights.sha256) identify the weights. The Uzu server binds to loopback port 18991. Run timings serially.

## Questions

Use the cached validation pages or follow the [public data setup](../solo/REPRODUCE.md) with offsets 0 through 2100 in steps of 100. The manifest check fails on changed text. Keep the text and replies local.

```bash
set -euo pipefail
mkdir -p .cache/uzu/long
node experiments/fuse_inputs.mjs .cache/uzu
node experiments/trellis_inputs.mjs
node experiments/trellis_inputs.mjs final
o=.cache/uzu/long/repeat
mkdir "$o"
cp research/uzu-long/{config,sources}.json "$o/"
mkdir "$o/final"
cp research/uzu-long/final/{config,sources}.json "$o/final/"
unset LAB_KV8 LAB_STATE LAB_TRACE_DIR LAB_UZU_TRACE LAB_UZU_ATTENTION LAB_UZU_PROMPT LAB_QTIP LAB_QTIP_CHECK LAB_STEP_TIMES LAB_SME LAB_UNPACK LAB_UNPACK_CHECK
```

## Scored build

The frozen implementation includes SME, the direct INT8 kernel, contiguous RMS normalization and two packed decoding experiments. The later attention and loader work is separate. Apply the [scored patch](scored.patch) to a scratch copy only. The [rollback patch](previous.patch) instead takes this round's current source back to the previous study. Never stack the patches.

```bash
patch -p0 < research/uzu-long/scored.patch
node experiments/trellis_inputs.mjs
bash experiments/build_trellis.sh
LAB_QTIP=1 LAB_QTIP_CHECK=1 .cache/uzu/qwen-s >"$o/check.json"
LAB_KV8=1 LAB_SME=1 node experiments/trellis_trials.mjs sme >"$o/sme.jsonl"
LAB_KV8=1 LAB_QTIP=1 node experiments/trellis_trials.mjs decode >"$o/mojo.jsonl"
LAB_KV8=1 LAB_SME=1 node experiments/trellis_server.mjs "$o" long
node experiments/trellis_long_stats.mjs "$o"
```

The harness checks the prompt manifest, warms both endpoints and appends every completed arm. To resume an interrupted trial, reuse that output directory with the same build and configuration. Keep any reserve questions in the log. For a separate run use a new output directory. Replot the archived measurements with `node experiments/trellis_long_stats.mjs` on the current checkout.

## Instrumented Uzu

Return to the current source in a separate scratch copy. Follow the [reference build instructions](../uzu-next/REPRODUCE.md) through applying `uzu_trace.patch` at commit `b5f88d15920063dbfc3230415877550fd22b37b2`. Apply the attention patch after it. Use fresh trace directories. The trace build is for diagnostics only. It copies intermediate activations, so keep its output in the local cache.

```bash
git -C .cache/uzu/ref apply "$PWD/experiments/uzu_attention.patch"
(
  cd .cache/uzu/ref
  export RUSTC=$(rustup which --toolchain nightly rustc)
  rustup run nightly cargo build --locked -p cli --no-default-features --features metal -j 5
)
bash experiments/build_trellis.sh
clang++ -std=c++20 -O3 -fobjc-arc -I.cache/llama-src/vendor/nlohmann -framework Metal -framework Foundation experiments/trellis_attention_check.mm -o .cache/uzu/long/attention-check
for task in guitar sphere circuit facts travel ethics; do
    d=.cache/uzu/long/full-$task
    mkdir "$d"
    LAB_UZU_ATTENTION=1 node experiments/trellis_server.mjs "$d" trace "$task"
    .cache/uzu/long/attention-check .cache/uzu/air/kv8.metallib "$d" >"$o/attn-$task.jsonl"
done
```

## Current worker

Use the unpatched project source for these commands. The first run also checks every decompressed signed byte against the CPU unpacker. The startup trial uses fresh processes, one excluded warmup pair and four alternating measurement pairs. Preserve its round zero records.

```bash
bash experiments/build_trellis.sh
LAB_KV8=1 LAB_QTIP=1 LAB_QTIP_CHECK=1 LAB_UNPACK_CHECK=1 .cache/uzu/qwen-s >"$o/verified.json"
LAB_KV8=1 LAB_QTIP=1 node experiments/trellis_trials.mjs pair >"$o/pair.jsonl"
node experiments/trellis_load.mjs >"$o/load.jsonl"
LAB_KV8=1 LAB_SME=1 LAB_UNPACK=1 node experiments/trellis_compare.mjs research/uzu-next validate 32 >"$o/final.jsonl"
node experiments/trellis_evidence.mjs "$o" .cache/uzu/long/full-
export LAB_KV8=1 LAB_UNPACK=1 LAB_SME=1
node experiments/trellis_server.mjs "$o/final" long
node experiments/trellis_long_stats.mjs "$o/final"
node experiments/trellis_limits.mjs
```

The two study directories use different prompt lists. Keep the final directory named `final` underneath the timing directory for the graph generator. Use the current source for both graph commands. The final worker uses the same layer graph and checkpoint as the first build. The two sets of prompts cannot establish a paired improvement across builds.

## Long attention replay

Run after timing, using the final instrumented reference. Row 1753 is a 35-token prompt with a 512-token reply. The prefix count controls the sparse capture schedule. The checker verifies each sampled activation and confirms the traced response hash against the release. Keep the trace directory out of the archive.

```bash
d=.cache/uzu/long/extended
mkdir "$d"
LAB_UZU_PROMPT=35 LAB_UZU_ATTENTION=1 node experiments/trellis_server.mjs "$d" trace 1753
.cache/uzu/long/attention-check .cache/uzu/air/kv8.metallib "$d" >"$o/final/extended.jsonl"
node experiments/trellis_evidence.mjs "$o" .cache/uzu/long/full- "$d"
```

To check the stored reports without loading weights, run from the project root.

```bash
shasum -a 256 -c research/uzu-long/sha256.txt
node experiments/trellis_evidence.mjs
node experiments/trellis_long_stats.mjs
node experiments/trellis_long_stats.mjs research/uzu-long/final
```

The SHA-256 manifest covers source and archived evidence. Regenerating the PNGs on another Mac may change the rendered fonts or PNG bytes. The separate binary manifests identify each local timing build. Their paths refer to the active build at the time of each measurement.
