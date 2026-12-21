# Repeat the M4 experiment

Run from the checkout root in Bash. Use a fresh cache for setup, or reuse the verified files here. Keep the machine idle while timing. No Python code runs in this inference path.

Use the [native prerequisites](../../README.md#build-and-reproduce-on-the-mac) and [Mojo GPU setup](../step/REPRODUCE.md). This build uses the project’s stock llama.cpp libraries, Mojo graph object, Clang, Metal 4.0, Mojo 1.2.0, Node and librsvg. Build the stock and native targets first if absent. Use the pinned [Q4_K_M GGUF](../solo/weights.sha256) for its tokenizer only.

```bash
set -euo pipefail
WITH_REFERENCE=1 ./engine/build.sh
./engine/build.sh --native
bash experiments/build_trellis.sh
```

## Pinned public inputs

```bash
b=.cache/uzu
mkdir -p "$b/v19" "$b/0.7.5"
repo=https://huggingface.co/trymirai/Qwen3.5-4B-S
rev=e7cb93ffb051446c1e5d540ba44dc77adb7537a6
for f in config.json model.safetensors tokenizer.json; do
    curl -fLsS --retry 3 "$repo/resolve/$rev/$f" -o "$b/v19/$f"
done
curl -fLsS --retry 3 https://github.com/trymirai/uzu/releases/download/0.7.5/mirai-aarch64-apple-darwin.tar.gz -o "$b/0.7.5/cli.tgz"
echo "3b545704ccb2f57202a91dde470a3d29e05b1546ecc567bc21951054b93f1c4f  $b/0.7.5/cli.tgz" | shasum -a 256 -c -
tar -xzf "$b/0.7.5/cli.tgz" -C "$b/0.7.5"
"$b/convert" "$b/v19" "$b/split"
printf '%s\n' '{"type":"hanashi","name":"qwen3.5"}' >"$b/split/encoding.json"
shasum -a 256 -c research/uzu/weights.sha256
node experiments/trellis_weights.mjs
./qwen mirai "What is the capital of France? Answer in one sentence." 10
```

The converter requires a new output directory. Skip the download and conversion on a prepared checkout. Use the three OpenAssistant validation page downloads in [the previous experiment](../fuse/REPRODUCE.md) before running the commands below. The driver verifies the [source manifest](../fuse/sources.json) and the SHA-256 of the rendered messages.

## Measurements

Use a new report directory. In a separate terminal, keep this loopback-only server running through both chat blocks. Stop it with Ctrl+C before the final calibration comparison. The driver reads the log to verify zero cached prompt tokens and recover backend TTFT.

```bash
cd .cache/uzu
0.7.5/mirai-aarch64-apple-darwin server --model "$PWD/split" --host 127.0.0.1 --port 18991 --no-prefix-cache --seed 123 >split.log 2>&1
```

From the checkout root, run one trial at a time.

```bash
set -euo pipefail
unset LAB_QTIP LAB_QTIP_CHECK
o=.cache/uzu/reproduction
mkdir "$o"
node experiments/fuse_inputs.mjs .cache/uzu
node experiments/trellis_screen.mjs >"$o/screen.jsonl"
node experiments/trellis_pick.mjs "$o"
node experiments/trellis_compare.mjs "$o" >"$o/chats.jsonl"
LAB_QTIP=1 LAB_QTIP_CHECK=1 .cache/uzu/qwen-s >"$o/check-all.json"
LAB_QTIP=1 node experiments/trellis_compare.mjs "$o" >"$o/repeat.jsonl"
LAB_QTIP=1 node experiments/qtip_pair.mjs >"$o/paired.jsonl"
node experiments/trellis_report.mjs "$o"
for f in chats repeat paired; do
    rsvg-convert -w 1680 "$o/$f.svg" -o "$o/$f.png"
done
```

The screen chooses the highest median post-first-token rate among four Mojo layouts after checking all output tokens against the SDOT control. To replay the recorded two-row layout exactly, copy [choice.json](choice.json) into the fresh directory after the screen. Keep the extra arithmetic experiment separate. Never select a winner on the six evaluation prompts.

The original first block predated the optional packed paths, and the repeat predated arithmetic reconstruction. The build above contains all paths. [The changes since the first block](after-chats.patch) and [since the repeat](after-repeat.patch) record these differences. Check the archive with `shasum -a 256 -c research/uzu/sha256.txt` from the checkout root.
