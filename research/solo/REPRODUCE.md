# Reproduce the M4 ordinary decode study

Start with the [pinned native and stock Release builds](../../README.md#build-and-reproduce-on-the-mac), [cached weights](../q6/models.txt), [local MAX installation](../4b-conversation/REPORT.md#reproduce-locally) and [compact KV and smart builds](../long50/REPRODUCE.md). The compiler for the GPU is Mojo 1.2.0 (2016d0cd) in MAX. This experiment uses Node, Bash, jq, curl, Clang, Xcode Metal tools and librsvg. Keep ports 18978 and 18982–18986 free. Run timing jobs serially.

Run from the project root. Use fresh build and output directories. The original local cache is ignored. The data preparation uses `.cache/solo` for the downloaded pages and the rendered prompts. It checks the 16 chat histories against [their recorded message IDs and SHA-256](sources.json). To reuse the existing input cache, skip the download and rendering steps. 

## Public histories

[OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) validation split, English, human reviewed, no deleted or synthetic messages. Repository revision observed during selection was `fdf72ae0827c1cda404aff25b6603abec9e3399b`. The public dataset viewer serves the current conversion, so the verified content hash identifies the actual inputs. No account IDs are needed for measurement. Text stays in the local cache.

```bash
set -euo pipefail
b=.cache/solo-repro
o="$b/results"
mkdir -p .cache/solo "$o"
for offset in {0..1300..100}; do
    curl -fsS --retry 3 "https://datasets-server.huggingface.co/rows?dataset=OpenAssistant%2Foasst1&config=default&split=validation&offset=$offset&length=100" -o ".cache/solo/$offset.json"
done
node experiments/solo_prompts.mjs
PROMPTS=.cache/solo/chats.json LAB_RENDER_ONLY=1 bash experiments/conversation.sh .cache/solo/render stock-q4 1 64
node experiments/polyglot_ids.mjs .cache/solo/render/prompts.json
shasum -a 256 .cache/solo/render/prompts.json
```

The rendered file should hash to `12af428980136385154d7174940f75d99827fad6e19ec85eed7c5f9e01f686cd`. Render with stock and send those IDs directly to every engine. Regenerate the four older FFN inputs if missing. These use the first four generated positions of older prompts for the operator test.

```bash
if [[ ! -s .cache/traffic/kv/libllama.1.dylib ]]; then
    mkdir -p .cache/traffic
    node experiments/build_shortlist.mjs .cache/traffic/kv catchup
fi
node experiments/build_smart.mjs "$b/smart"
node experiments/build_solo_profile.mjs "$b/probe" "$b/smart"
clang++ -O3 -std=c++17 -I.cache/llama-src/ggml/include -I.cache/llama-src/include \
    -I.cache/llama-src/vendor/nlohmann experiments/metal_profile.cpp -L.cache/stock-bin \
    -lggml -lggml-base -lllama -Wl,-rpath,"$PWD/.cache/stock-bin" -o "$b/capture"
for task in explain edit extract config; do
    f=.cache/verify30/$task-ffn
    if [[ ! -s "$f/input.f32" ]]; then
        mkdir -p "$f"
        jq -ec --arg task "$task" 'select(.arm=="stock" and .task==$task and .round==1)' results/4b-draft/requests.jsonl |
            "$b/capture" .cache/models/Qwen3.5-4B-Q4_K_M.gguf "$f" --four
    fi
done
```

## Run tests

```bash
bash experiments/solo_profile.sh "$b/profile" "$b/probe"
node experiments/solo_profile.mjs "$b/profile" "$o/profile.json"
bash experiments/solo_bf.sh "$b/bf"
node experiments/solo_stats.mjs bf "$b/bf" "$o"
node experiments/build_solo.mjs "$b/target"
bash experiments/solo_micro.sh "$b/target" "$b/masks" 27
cp "$b/masks/micro.json" "$o/masks.json"
node experiments/build_solo.mjs "$b/groups" groups
bash experiments/solo_micro.sh "$b/groups" "$b/micro" 80
cp "$b/micro/micro.json" "$o/"
bash experiments/solo_guard.sh "$b/groups" "$o/micro.json" "$b/guard" > "$o/guard.txt"
bash experiments/solo_profile.sh "$b/integration" "$b/probe" "$b/groups" "$o/micro.json"
node experiments/solo_verify.mjs "$b/integration" "$o"
bash experiments/solo_chat.sh "$b/chats" "$b/groups" "$o/micro.json"
node experiments/solo_stats.mjs q4 "$b/chats" "$o"
bash experiments/solo_profile.sh "$b/replay" "$b/probe" replay
node experiments/solo_replay.mjs "$b/replay" "$o"
node experiments/solo_plot.mjs "$o" profile q4 bf
for chart in profile chats max; do
    rsvg-convert -w 1800 "$o/$chart.svg" -o "$o/$chart.png"
done
```

The screen selects a specialization by its median elapsed time. A new run may select a different one. Keep the library directory in place because it stores absolute paths to the compiled Metal functions. The overlay is scoped to the test processes and does not change the installed CLI. To redraw just the recorded graphs, use `o=results/solo` with the final plotting commands.
