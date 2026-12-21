# Reproduce the isolated M4 study

Use Bash in a **scratch copy** of the checkout. The build commands below replace local binaries. Follow [M4 setup](../uzu/REPRODUCE.md) through model conversion and chat downloads. The model is [trymirai/Qwen3.5-4B-S at e7cb93f](https://huggingface.co/trymirai/Qwen3.5-4B-S/tree/e7cb93ffb051446c1e5d540ba44dc77adb7537a6). Keep the [weight checksums](../uzu/weights.sha256), GGUF tokenizer, native graph object, Mojo 1.2.0 GPU compiler and stock Mirai 0.7.5 binary. Use [OpenAssistant validation pages](../solo/REPRODUCE.md) at offsets 0 through 2100 in increments of 100. Node 26 and librsvg handle analysis. Leave local port 18991 free.

## Check the archive without running any model

```bash
shasum -a 256 -c research/uzu-packed/sha256.txt
node experiments/trellis_isolated_stats.mjs
node experiments/trellis_isolated_plot.mjs
```

The [binary hashes](binaries.sha256) identify the actual timed files and locked inputs. Rebuilding binaries or rendering with different fonts can change hashes. The [protocol](protocol.md) predates scoring. The separate length sweep and kernel screens are diagnostics.

## Build the control and candidate

Start with a new output directory and a clean shell with no LAB variables. The previous patch restores the old worker and its scripts. The timed patch reproduces the candidate before separating the old and new rotation kernels in the installed build. Restore sources after each build. The runner explicitly chooses each state library.

```bash
set -euo pipefail
d=.cache/uzu/packed
a=research/uzu-packed
o="$d/repeat"
mkdir -p "$d/old" .cache/uzu/long
mkdir "$o"
node experiments/fuse_inputs.mjs .cache/uzu
node experiments/trellis_inputs.mjs final
node experiments/trellis_isolated_inputs.mjs
cp "$a"/{sources,config,reference}.json "$o/"
clang -Wall -Werror experiments/trellis_memory.c -o "$d/memory"
patch -p0 < "$a/previous.patch"
bash experiments/build_trellis.sh
cp -R .cache/uzu/{qwen-s,air} "$d/old/"
patch -R -p0 < "$a/previous.patch"
patch -p0 < "$a/timed.patch"
bash experiments/build_trellis.sh --replay
cp .cache/uzu/qwen-s "$d/next"
cp .cache/uzu/force/replay "$d/replay"
cp .cache/uzu/air/state.metallib "$d/rot.metallib"
patch -R -p0 < "$a/timed.patch"
```

## Forced comparison

Allow 45 GB of temporary space. Follow the [trace setup](../uzu-force/REPRODUCE.md#forced-tokens) through the debug CLI build, including all three trace patches. Use Uzu source commit `b5f88d15920063dbfc3230415877550fd22b37b2`. The debug executable supplies the checkpoints. The unmodified release supplies the timings.

```bash
short=(guitar sphere circuit facts travel ethics)
for t in "${short[@]}"; do
  mkdir "$d/$t"
  LAB_UZU_FORCE=0 node experiments/trellis_server.mjs "$d/$t" trace "$t"
done
for t in 1766 1753; do
  mkdir "$d/$t"
  limit=128
  if [[ $t == 1753 ]]; then limit=512; fi
  LAB_UZU_FORCE=0 LAB_UZU_PROMPT=35 LAB_UZU_LIMIT=$limit node experiments/trellis_server.mjs "$d/$t" trace "$t"
done
LAB_STATE="$d/rot.metallib" LAB_PACKED_PREFILL=1 LAB_TILE=64 \
  "$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753} >"$o/parity.jsonl"
cmp "$a/parity.jsonl" "$o/parity.jsonl"
```

For each [raw tensor digest](trace-hashes.json), sort numbered filenames lexicographically. Hash each filename, a NUL, the decimal byte length, another NUL and the contents in order with SHA-256. The archive saves statistics and hashes. It excludes model buffers and chat text.

## Timings and plots

The [runner](../../experiments/trellis_isolated.mjs) waits for each process to exit before spawning the next. Run it to completion. After an interrupted block, start a fresh trial in a new directory. This prevents mixing partial histories. The synthetic sweep uses a repeated word in two orders, with a second one-token request per length in each process. The [raw questions](sources.json) are identified by dataset row and hash.

```bash
node experiments/trellis_isolated.mjs "$o"
node experiments/trellis_lengths.mjs "$o"
node experiments/trellis_isolated.mjs "$o/lengths"
# Reuse the archived separate diagnostic profiles for the kernel comparison panel.
cp "$a"/{expanded-stages,lean-stages,wide-compare,reg-compare,rot-stages}.jsonl "$o/"
node experiments/trellis_isolated_stats.mjs "$o"
node experiments/trellis_isolated_plot.mjs "$o"
```

To repeat the final profile independently, split encoders only for the following run. Use the same request generator with the old state library for the wider tile control. The [register patch](register.patch) applies to the previous Metal source. The early packed kernel and intermediate screens are retained as raw data. They do not enter the promotion test.

```bash
node -e 'for(let i=0;i<3;i++)for(let n of [24,32,53])console.log(JSON.stringify({prompt:" foo".repeat(n),batch:32,rows:14,limit:2}))' | \
  LAB_STAGES=1 LAB_STATE="$d/rot.metallib" LAB_PACKED_PREFILL=1 "$d/next" >"$d/profile.out" 2>"$d/profile.log"
grep dispatches "$d/profile.log" >"$o/rot-stages.jsonl"
LAB_PACKED_PREFILL=1 LAB_STATE="$d/rot.metallib" LAB_TRELLIS_WORKER="$d/next" node experiments/trellis_screen_packed.mjs split
LAB_PACKED_PREFILL=1 LAB_STATE="$d/rot.metallib" LAB_TRELLIS_WORKER="$d/next" node experiments/trellis_k.mjs
```

## Installed build

```bash
bash experiments/build_trellis.sh --replay
LAB_PACKED_PREFILL=1 LAB_TILE=64 .cache/uzu/force/replay \
  "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753} >"$d/recheck.jsonl"
cmp "$a/parity.jsonl" "$d/recheck.jsonl"
LAB_PACKED_PREFILL=1 node experiments/trellis_limits.mjs
LAB_KV8=1 LAB_QTIP=1 LAB_UNPACK=1 LAB_SME=1 node experiments/trellis_limits.mjs
./qwen mirai --packed "What is the capital of France? Answer in one sentence." 16
```
