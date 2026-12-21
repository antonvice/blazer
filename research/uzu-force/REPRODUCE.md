# Repeat the M4 comparison

Run Bash from the project root. A clean scratch copy avoids changing an existing installation. Follow the [original setup](../uzu/REPRODUCE.md) through model conversion and the [previous setup](../uzu-long/REPRODUCE.md) for the validation pages, native graph object, GGUF tokenizer and toolchains. The original [model checksums](../uzu/weights.sha256) still apply. The local server uses port 18991. Scoring needs three resident processes. Allow about 45 GB of temporary disk for the diagnostic buffers in addition to weights, dependencies and builds.

## Verify archived data without hardware

```bash
shasum -a 256 -c research/uzu-force/sha256.txt
node experiments/trellis_force_stats.mjs
node experiments/trellis_force_plot.mjs
```

The PNG bytes depend on the local fonts and librsvg. The separate [binary manifest](binaries.sha256) describes the locally timed executables and active kernels. Rebuilding can change their hashes. We retain only identifiers, hashes and numerical summaries in the archive. The [raw trace digests](trace-hashes.json) use SHA-256 per task. Sort the numbered buffer filenames lexicographically. For each file, append its filename, a NUL byte, its decimal byte length, another NUL byte and its raw contents to the digest. The temporary tensors can be regenerated from the pinned model.

## Rebuild the three arms

Use a fresh copy containing the earlier archived experiments. The reverse patch restores the previous engine and its scripts. It does not change Uzu. Restore the new source before building the candidate. The timed patch temporarily removes the one-shot CLI default change from the measured worker source. The JSON worker takes explicit modes for every timed request.

```bash
set -euo pipefail
d=.cache/uzu/force
o="$d/repeat"
mkdir -p "$d/old" "$o" .cache/uzu/long
unset LAB_SME LAB_STATE LAB_TRELLIS_WORKER LAB_QTIP LAB_QTIP_CHECK LAB_UNPACK_CHECK LAB_UNPACK LAB_STEP_TIMES
unset LAB_UZU_TRACE LAB_TRACE_DIR LAB_UZU_ATTENTION LAB_UZU_FORCE LAB_UZU_PROMPT LAB_CPU_ROWS LAB_PACKED_ROWS
patch -p0 < research/uzu-force/previous.patch
bash experiments/build_trellis.sh
cp -R .cache/uzu/{qwen-s,air} "$d/old/"
patch -R -p0 < research/uzu-force/previous.patch
patch -p0 < research/uzu-force/timed.patch
bash experiments/build_trellis.sh --replay
patch -R -p0 < research/uzu-force/timed.patch
cp .cache/uzu/qwen-s "$d/next"
cp .cache/uzu/air/state.metallib "$d/candidate.metallib"
node experiments/fuse_inputs.mjs .cache/uzu
node experiments/trellis_inputs.mjs final
node experiments/trellis_holdout.mjs
cp research/uzu-force/{config,sources}.json "$o/"
export LAB_KV8=1 LAB_UNPACK=1 LAB_TRELLIS_WORKER="$d/next" LAB_STATE="$d/candidate.metallib"
LAB_QTIP=1 LAB_QTIP_CHECK=1 LAB_UNPACK_CHECK=1 "$d/next" >"$o/dots.json"
```

## Calibration and scoring

Run each test alone. Calibration reuses known questions. The server appends complete arms and resumes the same trial on restart. Use an empty output directory to begin an independent run.

```bash
LAB_QTIP=1 node experiments/trellis_ablate.mjs packed >"$o/packed.jsonl"
LAB_SME=1 node experiments/trellis_ablate.mjs overlap >"$o/overlap.jsonl"
LAB_SME=1 LAB_QTIP=1 node experiments/trellis_ablate.mjs confirm >"$o/confirm.jsonl"
for n in 1152 2304 4608; do
  printf '{"user":"Write a short explanation of why the sea appears blue.","batch":32,"limit":1,"sme":true,"cpu_rows":%d}\n' "$n"
done | LAB_STEP_TIMES=1 LAB_SME=1 LAB_QTIP=1 "$d/next" >"$d/profile.jsonl" 2>"$d/span.log"
grep cpu_start "$d/span.log" >"$o/spans.jsonl"
LAB_QTIP=1 node experiments/trellis_server.mjs "$o" long
LAB_QTIP=1 node experiments/trellis_residency.mjs "$o" --run
```

The supplemental residency check uses the six known calibration questions in two, three, three, two worker order. The old worker runs before the packed and stock pair in three-worker rounds. Both rounds of each kind alternate the order within the pair. The separate `vm.csv` is a six-minute sample of system-wide `vm_stat` counters during the original holdout, polled every two seconds.

To check the installed CLI and the boundary tests after timing, rebuild from the restored source. Leave the timing and trace outputs in their own directories.

```bash
bash experiments/build_trellis.sh --replay
./qwen mirai "What is the capital of France? Answer in one sentence." 16
LAB_TRELLIS_WORKER=.cache/uzu/qwen-s LAB_STATE=.cache/uzu/air/state.metallib LAB_SME=1 LAB_QTIP=1 node experiments/trellis_limits.mjs
```

## Forced tokens

Start with fresh trace directories. Use the [pinned source instructions](../uzu-next/REPRODUCE.md) through applying `uzu_trace.patch` at Uzu commit `b5f88d15920063dbfc3230415877550fd22b37b2`. Then apply these two patches in order. The debug build dumps checkpoints. Only the stock 0.7.5 executable serves timed requests.

```bash
git -C .cache/uzu/ref apply "$PWD/experiments/uzu_attention.patch"
git -C .cache/uzu/ref apply "$PWD/experiments/uzu_force.patch"
(
  cd .cache/uzu/ref
  export RUSTC=$(rustup which --toolchain nightly rustc)
  rustup run nightly cargo build --locked -p cli --no-default-features --features metal -j 5
)
short=(guitar sphere circuit facts travel ethics)
for t in "${short[@]}"; do
  mkdir "$d/$t"
  LAB_UZU_FORCE=2 node experiments/trellis_server.mjs "$d/$t" trace "$t"
done
for t in 1766 1753; do
  limit=128
  if [[ $t == 1753 ]]; then limit=512; fi
  mkdir "$d/$t"
  LAB_UZU_FORCE=0 LAB_UZU_PROMPT=35 LAB_UZU_LIMIT=$limit node experiments/trellis_server.mjs "$d/$t" trace "$t"
done
"$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics} >"$o/after.jsonl"
export LAB_QTIP=1 LAB_PACKED_ROWS=14
"$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766} >"$o/packed-force.jsonl"
"$d/replay" "$d/1753" >"$o/extended.jsonl"
LAB_SME=1 "$d/replay" "$d"/{guitar,facts} >"$o/serial-force.jsonl"
LAB_SME=1 LAB_CPU_ROWS=4608 "$d/replay" "$d"/{guitar,facts} >"$o/async-force.jsonl"
for op in {p,s,t,v}{26,46,47,48}; do
  /opt/homebrew/opt/llvm/bin/llvm-dis .cache/uzu/air/k_qtip_${op}_*.air -o "$d/$op.ll"
done
node experiments/trellis_audit.mjs "$o"
cp research/uzu-force/before.jsonl "$o/"
node experiments/trellis_force_stats.mjs "$o" --local
node experiments/trellis_force_plot.mjs "$o"
```

The last copy supplies the historical failure counts for comparison. To regenerate those counts in a second scratch copy with the same cache, apply `previous.patch`. The previous worker lacks the include guard and CPU row option. Adapt the offline checker there only.

```bash
sed -i '' '/^int main(/,$d' experiments/trellis.mm
sed -i '' '/LAB_CPU_ROWS/d; /if((run.rows!=2/c\
    if(run.rows!=2)
' experiments/trellis_force.mm
lib="$PWD/.cache/stock-bin"
clang -c -mcpu=apple-m4 experiments/trellis_dot.S -o .cache/uzu/dot.o && clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} experiments/trellis_force.mm experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o .cache/uzu/force/replay

unset LAB_QTIP LAB_PACKED_ROWS
LAB_STATE="$d/old/air/state.metallib" LAB_SME=1 "$d/replay" "$d"/{guitar,sphere,circuit,facts} >"$o/before.jsonl"
```

The isolation test uses the current checkout with the historical state library as the first argument. It compares one decode update at a time with the preceding reference state and activations. Output columns give the library label, number of layers with any differing state and number of differing BF16 outputs.

```bash
clang++ -std=c++20 -O3 -fobjc-arc -I.cache/llama-src/vendor/nlohmann -framework Metal -framework Foundation experiments/trellis_delta.mm -o .cache/uzu/force/delta
"$d/delta" "$d/old/air/state.metallib" "$d/candidate.metallib"
```
