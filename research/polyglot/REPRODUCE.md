# Reproduce the M4 multilingual run

Use the [Release builds](../../README.md#build-and-reproduce-on-the-mac) including the unmodified stock executable, [local MAX setup](../4b-conversation/REPORT.md#reproduce-locally), and [pinned weights](../q6/models.txt). The scripts expect the existing project layout on Apple Silicon, Mojo 1.2.0, Node 26, Bash, jq, curl, Clang, and librsvg. Keep ports 18978 and 18982–18986 free. Run from the workspace root, with only one active GPU workload. This measures warmed local servers. It does not include model download, load or compilation.

## Set up

Use a new relative path. The public CLI expects the smart library in `.cache/polyglot/smart`. The benchmark driver accepts its own build directory. The live setup already has the KV and timing overlays. All build scripts require new output directories. Rebuild overlays whenever the pinned source or native build changes.

```sh
set -eu
b=.cache/reproduce-polyglot
o="$b/results"
mkdir "$b" "$o"
mkdir -p .cache/traffic .cache/m4-study
if [ ! -s .cache/traffic/kv/libllama.1.dylib ]; then
  node experiments/build_shortlist.mjs .cache/traffic/kv catchup
fi
if [ ! -s .cache/m4-study/probe1/stages/libllama-server-impl.dylib ]; then
  node experiments/build_m4_probes.mjs .cache/m4-study/probe1
fi
node experiments/polyglot_prompts.mjs "$o/prompts.json"
cmp results/polyglot/prompts.json "$o/prompts.json"
shasum -a 256 -c results/polyglot/frozen.sha256
node experiments/build_smart.mjs "$b/smart"
clang++ -std=c++17 -O2 experiments/smart_test.cpp "$b/smart/smart.o" -o "$b/test-policy"
"$b/test-policy"
```

## Timing and parity

`max0` renders all 32 messages through the stock template, disables thinking and saves the token IDs. Pass these IDs to every engine. Reconstruct the UTF-8 bytes from MAX's own vocabulary and verify returned IDs. A preliminary text-input run showed three tokenization differences in the first half. Its timings are excluded. Use a separate unrelated warmup before each arm. The BF16 order is MAX then native for the first half and native then MAX for the second.

```sh
bash experiments/polyglot_bf.sh "$b" max0
node experiments/polyglot_ids.mjs "$b/render/prompts.json"
bash experiments/polyglot_q4.sh "$b" check
node experiments/polyglot_stats.mjs "$b" "$o" check
bash experiments/smart_parity.sh "$b" "$o"
bash experiments/polyglot_q4.sh "$b" test
node experiments/polyglot_stats.mjs "$b" "$o" test
bash experiments/polyglot_bf.sh "$b" smart0
bash experiments/polyglot_bf.sh "$b" smart1
bash experiments/polyglot_bf.sh "$b" max1
node experiments/polyglot_stats.mjs "$b" "$o" final
bash experiments/polyglot_followup.sh "$b" "$o"
node experiments/polyglot_plot.mjs "$o"
for f in engines languages policy followup; do
    rsvg-convert -w 1800 "$o/$f.svg" -o "$o/$f.png"
done
```

The four-prompt check uses older conversations to compare fixed MTP, the combined changes and an adaptive vocabulary variant without the three calibration tokens or shutdown. The diagnostic binary forces a stop at the same first window boundary in two separate processes. One keeps updating the unused draft KV. The other skips it. Compare the complete target logit vector and recurrent state on the first and twelfth target-only steps. Both processes then answer an unrelated fresh request. Neither diagnostic path is used for the timed comparisons.

The follow-up builds a separate library with the three timing samples interleaved after verification passes 2, 4 and 6. It uses 12 additional prompts, plain llama.cpp, the original smart path and the interleaved path. Each of the six orders occurs twice. The 32-prompt results remain separate. To check sensitivity to the language mix in the main results, the validator resamples 16 languages with replacement 10,000 times, keeping each conversation and report together. It reports the 2.5th and 97.5th percentiles of the paired median for each metric.

The Q4 order is balanced separately for each task type. Each engine runs four times in every position within a type and each pair runs in each direction eight times. BF16 runs one resident engine at a time. Each row of `requests.jsonl` includes the decoded text, hash, input and output lengths, and client timings. Rows in `stages.json` store the prompt flag, batch width, accepted proposals, draft time, target time, trim time and total step time in microseconds. A price record contains the solo target median, eight-pass elapsed time, pass count, accepted tokens and shutdown decision. Head records include eligibility, selected candidate count, changed rows, missed input IDs and update time in microseconds.

## Build the CLI

For a fresh installation with the default paths, run the following after building the native backend and compact KV library. The smart server is a separate overlay. Existing configurations remain available.

```sh
mkdir -p .cache/polyglot
if [ ! -s .cache/polyglot/smart/libllama-server-impl.dylib ]; then
  node experiments/build_smart.mjs .cache/polyglot/smart
fi
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o "$b/qwen"
TEST_CLI="$b/qwen" bash experiments/smart_cli.sh "$b/cli"
install -m 755 "$b/qwen" .cache/native/blazer
bash experiments/polyglot_refresh.sh "$b/refresh" "$o"
```
