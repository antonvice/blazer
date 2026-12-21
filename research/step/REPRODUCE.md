# Reproducing the recurrent projection experiment

Use the [stock and native builds](../../README.md#build-and-reproduce-on-the-mac), [recorded weights](../solo/weights.sha256) and [previous experiment's setup](../solo/REPRODUCE.md). This uses the same M4, MAX 26.7.0 installation, Mojo 1.2.0 (2016d0cd) GPU compiler, Xcode Metal tools, Node, Clang, jq, Bash, curl and librsvg. Render the same 16 OpenAssistant conversations into `.cache/solo/render/prompts.json`. The four earlier calibration cases come from [recorded token IDs](../4b-draft/requests.jsonl). The smart server and compact KV model are needed for the MTP diagnostics only.

Use a new directory relative to the repository root. Keep the compiled backend in its original folder because the generated library uses absolute paths. Keep ports 18978 and 18982–18986 free. Run tests sequentially. No system libraries need to be replaced.

## Profile and select

```bash
set -euo pipefail
b=.cache/repeat-step
o="$b/results"
mkdir -p "$o"
shasum -a 256 -c results/solo/weights.sha256
node experiments/solo_prompts.mjs
node experiments/polyglot_ids.mjs .cache/solo/render/prompts.json
shasum -a 256 .cache/solo/render/prompts.json
node experiments/build_step.mjs "$b/metal"
bash experiments/step_profile.sh "$b/runs"
bash experiments/step_screen.sh "$b/runs" "$b/metal" "$o"
bash experiments/step_check.sh "$b/runs" "$b/metal" "$o"
```

The rendered file's SHA-256 is `12af428980136385154d7174940f75d99827fad6e19ec85eed7c5f9e01f686cd`. The screen uses 38 positions per task, discarding the first two. One context per arm holds its own state. The arithmetic and layer-count checks abort on disagreement. The diagnostics take snapshots only after synchronization, separately from the HTTP runs.

The seven positions in `LAB_SOLO` enable Q4_K down, Q6_K down, Q5_K recurrent output, Q5_K recurrent input, Q4_K recurrent gate, delta update and gate/up in that order. Zero keeps the native path. One and two choose one or two output rows, except for delta where they choose one or four. Gate/up supports one setting. This is an experimental backend switch and has no effect on the installed CLI.

## Long answer and near-tie diagnostic

The following commands replay the configurations from this report even if a fresh run chooses different tiles. Use the [existing setup](../long50/REPRODUCE.md) to build `.cache/traffic/kv` if missing. The regular diagnostic uses the live shutdown policy. The margin probe fixes the first shutdown decision to prevent timing noise changing the history. It saves only five logit vectors for each run.

```bash
node experiments/build_smart.mjs "$b/smart"
node experiments/build_solo_profile.mjs "$b/probe" "$b/smart"
for choice in 0002010 0002000 0000010; do
    d="$o/$choice"
    mkdir -p "$d"
    jq -n --arg winner "$choice" '{winner:$winner}' > "$d/confirmation.json"
    LAB_STEP_TRACE=1 bash experiments/solo_profile.sh "$b/halt-$choice" "$b/probe" "$b/metal" "$d/confirmation.json"
    node experiments/step_halt.mjs "$b/halt-$choice" "$d"
done
bash experiments/step_margin.sh "$b/score" "$b/metal" "$o" "$b/probe" "$b/smart"
```

The original combined trace is [halt.json](halt.json). Its selection came from [confirmation.json](confirmation.json). For a rerun the code above keeps each choice in its own directory. A live run can finish without shutting down. In that case, zero observed solo steps gives no post-shutdown evidence.

## Compare complete requests

```bash
bash experiments/step_chat.sh "$b/chats" "$b/metal" "$o/0002000/confirmation.json" | tee "$b/chat.log"
node experiments/solo_stats.mjs q4 "$b/chats" "$o"
bash experiments/step_isolate.sh "$b/runs" "$b/metal" "$o"
bash experiments/step_bf.sh "$b/bf" "$o" | tee "$b/bf.log"
node experiments/step_plot.mjs "$o" operators chats max
for f in operators chats max; do
    rsvg-convert -w 1800 "$o/$f.svg" -o "$o/$f.png"
done
```

[The native vs MAX repeat](../../experiments/step_bf.mjs) combines the new reversed order with the [previous measured block](../solo/bf-summary.json). To run both blocks from scratch, use the previous study's BF16 commands and point that script's first input directory at those results. To redraw only the recorded figures, use `o=results/step` with the final plotting commands.

## Public CLI and independent chats

The launcher expects the library at `.cache/step/metal`. Build there once for the current native build. Recompile the launcher if the local build predates the new flag. The smart combination requires the standard `.cache/traffic/kv` and `.cache/polyglot/smart` overlays. For the [eight held-out histories](fresh-sources.json), reuse the previous experiment's cached pages and fetch the four additional validation pages below. Input preparation checks message IDs and a digest and leaves the text in the local cache.

```bash
if [[ ! -f .cache/step/metal/qkv2.metallib ]]; then
    mkdir -p .cache/step
    node experiments/build_step.mjs .cache/step/metal
fi
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o .cache/native/blazer
bash experiments/step_cli_check.sh .cache/native/blazer
bash experiments/step_live.sh "$b/live"
for offset in 1400 1500 1600 1700; do
    curl -fsS --retry 3 "https://datasets-server.huggingface.co/rows?dataset=OpenAssistant%2Foasst1&config=default&split=validation&offset=$offset&length=100" -o ".cache/solo/$offset.json"
done
bash experiments/step_fresh.sh "$b/longer" "$o"
node experiments/step_plot.mjs "$o" fresh
rsvg-convert -w 1800 "$o/fresh.svg" -o "$o/fresh.png"
```

## Recheck the slower response

The friendship follow-up finished early and lost in both orders. Repeat it with three resident servers including the native control. The three-server setup specifies a microbatch of 1,024. Use the original 128-token cap and allow natural completion. Keep these additional measurements separate from the held-out set.

```bash
jq '{friend}' "$b/longer/prompts.json" > "$b/friend.json"
bash experiments/step_chat.sh "$b/friend" "$b/metal" "$o/0002000/confirmation.json" "$b/friend.json" 128 | tee "$b/friend.log"
jq -c 'del(.text,.ids)' "$b/friend/requests.jsonl" > "$o/friend-requests.jsonl"
jq 'map_values(del(.tasks))' "$b/friend/checks.json"
```
