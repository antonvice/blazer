# Reproduce the packed decode study

## Review the evidence offline

Run in Bash from the checkout root with Node 26 and librsvg. The [protocol](protocol.md) defines the decision rules. The hashes cover this archive and the relevant sources. PNG font rendering may differ on another machine.

```bash
a=research/uzu-decode
shasum -a 256 -c "$a/sha256.txt"
node experiments/trellis_decode_stats.mjs "$a"
node experiments/trellis_isolated_stats.mjs "$a"
node experiments/trellis_isolated_plot.mjs "$a"
```

## Build in a scratch checkout

Start with no LAB variables. The [original setup](../uzu/REPRODUCE.md) covers the native graph, Mojo GPU 1.2.0, Metal 4, tokenizer, pinned converted 4B-S and unmodified Uzu 0.7.5 release. Populate the OpenAssistant validation cache at offsets 0 through 2100 in steps of 100 using [the earlier data setup](../solo/REPRODUCE.md). It supplies the calibration and replay prompts. The following commands replace binaries in that scratch checkout. Keep the original evidence directory separate from the new output. The [previous patch](previous.patch) rolls back the edited shared files to their previous hashes. Added files are unused by that build.

```bash
set -euo pipefail
a=research/uzu-decode
d=.cache/uzu/decode
o="$d/repeat"
mkdir -p "$d/old" .cache/uzu/long
mkdir "$o"
cp "$a"/{config,sources,reference}.json "$o/"
cp "$a"/protocol.md "$o/"
node experiments/fuse_inputs.mjs .cache/uzu
node experiments/trellis_inputs.mjs final
mkdir -p "$d/inputs"
for ((offset=0;offset<2000;offset+=100)); do
  curl -fsS --retry 2 --max-time 18 "https://datasets-server.huggingface.co/rows?dataset=OpenAssistant%2Foasst1&config=default&split=train&offset=$offset&length=100" -o "$d/inputs/$offset.json"
done
node experiments/trellis_isolated_inputs.mjs decode
patch -p0 <"$a/previous.patch"
cp experiments/qtip.mojo "$d/old/"
bash experiments/build_trellis.sh
cp -R .cache/uzu/{qwen-s,air} "$d/old/"
patch -R -p0 <"$a/previous.patch"
# The last text-only repair came after timing.
patch -R -p0 <"$a/utf8.patch"
bash experiments/build_trellis.sh --replay
cp .cache/uzu/qwen-s "$d/next"
cp .cache/uzu/force/replay "$d/replay"
patch -p0 <"$a/utf8.patch"
clang -Wall -Werror experiments/trellis_memory.c -o "$d/memory"
cp "$d"/old/air/{packed,kv8,{v,g,j,e,a,c,i,m,n,r,o}{26,46,47,48}}.metallib .cache/uzu/air/
```

Questions come from [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1). The dataset viewer serves a live conversion. The input script verifies every selected ID and trimmed-text SHA-256 plus the combined prompt map against [sources.json](sources.json). Its validation checks all previous OASST1 prompt manifests. Raw text remains local.

## Check the arithmetic

Use the [instrumented Uzu build](../uzu-force/REPRODUCE.md#forced-tokens) at commit `b5f88d15920063dbfc3230415877550fd22b37b2`. It writes roughly 40 GB of temporary model buffers, so allow at least 45 GB of free disk space. Use port 18991 only on loopback. The [tensor hashes](trace-hashes.json) use the [previous digest scheme](../uzu-packed/REPRODUCE.md#forced-comparison).

```bash
for t in guitar sphere circuit facts travel ethics; do
  mkdir "$d/$t"
  LAB_UZU_FORCE=0 node experiments/trellis_server.mjs "$d/$t" trace "$t"; echo $t
done
for t in 1766 1753; do
  mkdir "$d/$t"; limit=128
  if [[ $t == 1753 ]]; then limit=512; fi
  LAB_UZU_FORCE=0 LAB_UZU_PROMPT=35 LAB_UZU_LIMIT=$limit node experiments/trellis_server.mjs "$d/$t" trace "$t"; echo $t
done
(
export LAB_PACKED_PREFILL=1 LAB_FFN=7 LAB_ROW_REUSE=15 LAB_TILE=64 LAB_TRELLIS_WORKER="$d/next"
"$d/replay" "$d"/{guitar,sphere,circuit,facts,travel,ethics,1766,1753} >"$o/parity.jsonl"
cmp "$a/parity.jsonl" "$o/parity.jsonl"
node experiments/trellis_limits.mjs >"$o/limits.json"
node experiments/trellis_ffn_screen.mjs 0,1,2,4,7,15 2 10 >"$o/reuse.jsonl"
)
node experiments/trellis_decode_cal.mjs "$o" --profile
node experiments/trellis_decode_cal.mjs "$o" >"$o/calibration.jsonl"
```

LAB_FFN=7 selects the established fusion, centering and tile behavior. LAB_ROW_REUSE=15 independently selects eight-row reuse for all four projection groups. The per-request field `plan` in the screen logs denotes the row mask when the row selector is enabled.

## Time the frozen workers

The [binary manifest](binaries.sha256) records the local scoring environment. Check those hashes on the original machine. Recompiled workers can have different hashes. The [runner](../../experiments/trellis_isolated.mjs) starts and warms one process at a time, waits for exit, then advances to the next arm. Start with a clean output directory after interruptions. The candidate and prior load the same shared Metal libraries. Only the candidate uses the w, x and y entry points.

```bash
node experiments/trellis_isolated.mjs "$o"
# Reuse the separate diagnostic sweeps for the kernel panel only.
cp "$a"/{bracket,layout,rows}.jsonl "$o/"
mkdir "$o/aligned"
cp "$a/aligned/calibration.jsonl" "$o/aligned/"
node experiments/trellis_decode_stats.mjs "$o"
node experiments/trellis_isolated_stats.mjs "$o"
node experiments/trellis_isolated_plot.mjs "$o"
```

## Verify text handling

On the original machine, `node experiments/trellis_response.mjs 1185` replays the one timed difference beyond whitespace and checks both scored hashes. It starts the frozen worker then stock, in sequence. The [installed worker check](fixed.json) used the same 256-token limit after rebuilding from the repaired source. The [installed hashes](installed.sha256) cover the CLI and repaired worker. The earlier [scored CLI hashes](scored-cli.sha256) refer to those paths just before the repair. The original scored worker remains at `.cache/uzu/decode/next`.

## Repeat the projection sweeps

Run outside the timed chat trial. Each command buffer covers one role and tape format. The [generator](../../experiments/trellis_decode_gen.mjs) reads the **previous** qtip source to reconstruct the trial variants. The early [arithmetic](inner.jsonl), [rotation](rotate.jsonl) and [alignment](align.jsonl) screens used a different run order. Only the later interleaved sweeps feed the final kernel comparison. The rejected aligned full-worker source is preserved in a [patch](aligned/trial.patch) against the previous engine. Its new trellis_rows file must start absent in that scratch build.

```bash
lib="$PWD/.cache/stock-bin"
link_worker() {
    clang++ -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
        "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
        -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$2"
}
link_worker experiments/trellis_decode.mm "$d/sweep"
export LAB_ALIGN=1
set -euo pipefail
gen() {
  local id=$1 rounds=$2; shift 2
  local folder="$d/$id"
  mkdir -p "$folder"
  node experiments/trellis_decode_gen.mjs "$d/old/qtip.mojo" "$folder/variants.mojo" "$@"
  .cache/max/bin/mojo build --target-accelerator=apple-m4 --emit air -O3 "$folder/variants.mojo" -o "$folder/k.bc"
  for f in "$folder"/k_variants_*.air; do
    local name=${f##*/k_variants_}; name=${name%%_*}
    xcrun metallib "$f" -o "$folder/$name.metallib"
  done
  "$d/sweep" "$folder" "$rounds" old "$@" > "$o/$id.jsonl"
  wc -l "$o/$id.jsonl"
}

gen bracket 28 wide wideraw pair lane shift raw
gen layout 20 short shortbig early narrow big widebig widenarrow wideearly wide
gen rows 20 big bigsmall bigtiny maxrows maxrowssmall bigearly widebig widebigsmall wideearly
```
