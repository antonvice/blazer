# Repeating the M4 QTIP study

Start from a scratch copy of this checkout. Use Bash at the project root. Follow the [earlier setup](../uzu/REPRODUCE.md) through the model conversion and chat downloads. Keep the GGUF tokenizer, .cache/native objects, converted split checkpoint, Xcode Metal toolchain and 0.7.5 release. A checksum in [weights.sha256](../uzu/weights.sha256) identifies each model input. No server should already be listening on 18991.

## Trace the reference

Use a fresh cache for the trace. The patch captures buffers of at most 4 MiB among the first 135 selected bindings. Keep that data and the GPU capture local because they can include model data. Only the unmodified release serves scored requests.

```bash
set -euo pipefail
b=.cache/uzu/next
o=.cache/uzu/repeat-next
mkdir -p "$b"/{uzu,ours} "$o"
unset LAB_KV8 LAB_STATE LAB_TRACE_DIR LAB_UZU_TRACE LAB_QTIP LAB_QTIP_CHECK LAB_STEP_TIMES
node experiments/fuse_inputs.mjs .cache/uzu
git clone --branch 0.7.5 --depth 1 https://github.com/trymirai/uzu .cache/uzu/ref
git -C .cache/uzu/ref rev-parse HEAD  # b5f88d15920063dbfc3230415877550fd22b37b2
git -C .cache/uzu/ref apply "$PWD/experiments/uzu_trace.patch"
(
  cd .cache/uzu/ref
  export RUSTC=$(rustup which --toolchain nightly rustc)
  rustup run nightly cargo build --locked -p cli --no-default-features --features metal -j 5
)
node experiments/trellis_server.mjs "$b/uzu" trace
```

This run used nightly Rust 1.102.0 (09a4ad6b6). The release log, chat data and trace use exclusive or fresh output paths. For a new run, choose a fresh working directory or archive an old cache first.

## Timing build

The scored experiments ran before the numerical changes. The [timed patch](timed.patch) goes from current source to that build. Apply it only in the scratch copy. The [legacy patch](legacy.patch) instead goes directly from current source to the earlier study. Never stack them.

```bash
patch -p0 < research/uzu-next/timed.patch
bash experiments/build_trellis.sh
cp .cache/uzu/air/state.metallib "$b/before.metallib"
node -e 'console.log(JSON.stringify({user:require("./.cache/uzu/chats.json").guitar[0].content.trim(),limit:2}))' >"$b/first.json"
LAB_TRACE_DIR="$b/ours" .cache/uzu/qwen-s <"$b/first.json" >"$b/lab.json"
node experiments/trellis_diff.mjs >"$o/parity.json"
clang++ -O3 -std=c++20 -mcpu=apple-m4 -I.cache/llama-src/vendor/nlohmann experiments/trellis_sme.cpp experiments/trellis_sme.S experiments/trellis_dot.S -o .cache/uzu/next/sme
clang -O2 -fobjc-arc experiments/trellis_io.m -lIOReport -framework Foundation -o .cache/uzu/next/io
clang++ -O3 -std=c++20 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/vendor/nlohmann -framework Metal -framework Foundation experiments/trellis_probe.mm -o .cache/uzu/next/probe
LAB_QTIP=1 LAB_QTIP_CHECK=1 .cache/uzu/qwen-s >"$o/check.json"
"$b/sme" >"$o/sme.jsonl"
LAB_QTIP=1 node experiments/trellis_tune.mjs "$o" >"$o/tune.jsonl"
# For the exact recorded configuration copy research/uzu-next/choice.json to "$o".
if [[ $(node -p "require('./$o/choice.json').rows") -ge 5 ]]; then export LAB_QTIP=1; fi
node experiments/trellis_server.mjs "$o"
LAB_QTIP=1 node experiments/trellis_bandwidth.mjs "$o" >"$o/bandwidth.jsonl"
unset LAB_QTIP
"$b/probe" "$PWD" >"$o/metal-api.jsonl"
MTL_CAPTURE_ENABLED=1 "$b/probe" "$PWD" "$PWD/$b/ffn.gputrace"
patch -R -p0 < research/uzu-next/timed.patch
bash experiments/build_trellis.sh
```

Open the capture in Xcode. Use [Profile after Replay](https://developer.apple.com/documentation/xcode/optimizing-gpu-performance), select Compute Encoder 0 and record Compute Kernel, Performance Limiters and Memory counters following the [recorded schema](xcode.json). Save as `$o/xcode.json`. The IOReport sampler depends on private macOS channel names and checks byte units. Unsupported channels should fail the run. The helper uses the [AMC graphics channels](https://github.com/si-software-lab/siliconscope/blob/main/docs/ioreport-channels.md).

## Numerical changes and corrected timings

The instrumented release's first three recurrent layers use 33 bindings per layer. During the investigation the capture limit rose from 100 to 135 to include attention. The final trace patch works for both. To reproduce intermediate states, start from current source. The variant patches below are diagnostic source differences applied to a local copy.

```bash
node -e 'console.log(JSON.stringify({...require("./.cache/uzu/next/first.json"),batch:32,parts:8}))' >"$b/full.json"
sed 's/"parts":8/"parts":0/' "$b/full.json" >"$b/single.json"
cp experiments/trellis.metal "$b/replay.metal"
compile_variant(){
    xcrun -sdk macosx metal -fmodules-cache-path=.cache/uzu/modules -std=metal4.0 -o "$b/$1.metallib" "$b/replay.metal"
}
capture_variant(){
    mkdir -p "$b/$1"
    LAB_STATE="$b/$2.metallib" LAB_TRACE_DIR="$b/$1" .cache/uzu/qwen-s <"$b/$3.json" >"$b/$1.json"
    node experiments/trellis_diff.mjs "$1" >"$o/$1.json"
}
for mode in mixed scaled ordered fixed offset; do
    patch "$b/replay.metal" < "research/uzu-next/variants/$mode.patch"
    compile_variant "$mode"
done
cp .cache/uzu/air/state.metallib "$b/current.metallib"
capture_variant before before full
for mode in offset fixed ordered scaled; do capture_variant "$mode" "$mode" full; done
capture_variant unsplit scaled single
capture_variant final mixed full
capture_variant direct mixed single
capture_variant reduce current full
capture_variant wide current single
capture_variant default current first
clang++ -std=c++20 -O3 -mcpu=apple-m4 -I.cache/llama-src/vendor/nlohmann -ffp-contract=off experiments/trellis_scale.cpp -o .cache/uzu/next/scale
"$b/scale" >"$o/scales.jsonl"
patch -p0 < research/uzu-next/corrected/timed.patch
bash experiments/build_trellis.sh
node experiments/trellis_compare.mjs "$o" prefill >"$o/prefill.jsonl"
LAB_STEP_TIMES=1 node experiments/trellis_compare.mjs "$o" validate >"$o/validated.jsonl" 2>"$b/profile.log"
grep '^{' "$b/profile.log" >"$o/steps.jsonl"
mkdir "$o/corrected"
cp research/uzu-next/corrected/choice.json "$o/corrected/"
node experiments/trellis_server.mjs "$o/corrected"
patch -R -p0 < research/uzu-next/corrected/timed.patch
bash experiments/build_trellis.sh
```

## Four-block trace and optional INT8 attention

The worker can load a diagnostic Metal library via `LAB_STATE`. For everyday use the integrated packed implementation is selected by `LAB_KV8=1`. Its query and cache buffers use 260 bytes per head. Use the GPU decode path with it.

```bash
mkdir "$b/uzu-sphere"
node experiments/trellis_server.mjs "$b/uzu-sphere" trace sphere
for mode in kv8 packed rotated; do
    cp experiments/trellis.metal "$b/replay.metal"
    patch "$b/replay.metal" <"research/uzu-next/variants/$mode.patch"
    compile_variant "$mode"
    LAB_STATE="$b/$mode.metallib" node experiments/trellis_compare.mjs "$o" validate 32 >"$o/$mode.jsonl"
done
for pair in deep:guitar sphere:sphere; do
    name=${pair%:*}
    task=${pair#*:}
    node -e 'console.log(JSON.stringify({user:require("./.cache/uzu/chats.json")[process.argv[1]][0].content.trim(),limit:16,batch:32}))' "$task" >"$b/$name-in.json"
    for mode in base kv8 packed rotated verify; do
        dir="$mode-$name"
        unset LAB_STATE LAB_KV8
        case $mode in
            base) dir=$name ;;
            verify) export LAB_KV8=1 ;;
            *) export LAB_STATE="$b/$mode.metallib" ;;
        esac
        mkdir -p "$b/$dir"
        LAB_TRACE_DIR="$b/$dir" .cache/uzu/qwen-s <"$b/$name-in.json" >"$b/$dir.json"
        if [[ $mode == base ]]; then
            for layer in 0 1 2 3; do
                node experiments/trellis_diff.mjs "$dir" "$task" "$layer" >"$o/$dir-$layer.json"
            done
        else
            node experiments/trellis_diff.mjs "$dir" "$task" 3 >"$o/$dir.json"
        fi
    done
done
unset LAB_STATE LAB_KV8
LAB_KV8=1 node experiments/trellis_compare.mjs "$o" validate 32 >"$o/packed-worker.jsonl"
printf '%s\n' '{"user":"hi","rows":0}' '{"user":"hi","batch":33}' '{"user":"hi","parts":3}' '{"user":"hi","batch":32,"limit":2}' | LAB_KV8=1 .cache/uzu/qwen-s >"$o/guards.jsonl"
node experiments/trellis_stats.mjs "$o"
for name in measures first corrected/results; do
    rsvg-convert -w 1665 "$o/$name.svg" -o "$o/$name.png"
done
shasum -a 256 -c research/uzu-next/sha256.txt
```

The checksum command checks the published archive from the project root. New timings naturally vary. Reproduce numerical comparisons using the recorded JSON fields and hashes. Never use the profiled or instrumented runs for HTTP scores.
