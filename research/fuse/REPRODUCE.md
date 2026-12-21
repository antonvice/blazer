# Repeat the fusion trials

Use the [native Release build](../../README.md#build-and-reproduce-on-the-mac), [weights](../solo/weights.sha256), [Mojo GPU and smart MTP setup](../step/REPRODUCE.md) and the same [OpenAssistant page cache](../solo/REPRODUCE.md). The prior Metal build is `.cache/step/metal`. The MTP trace uses the instrumented server built with `node experiments/build_solo_profile.mjs .cache/solo/replay-probe .cache/polyglot/smart`. Keep the matching compact head and KV build installed. Use Bash from the repository root. Leave loopback ports 18978 and 18982–18986 free.

Each new series needs new directories. The example uses paths relative to the checkout. No changes to model weights are necessary. All model scoring runs locally. The curl commands fetch three public validation pages and can be skipped if those pages are already cached.

```bash
set -euo pipefail
b=.cache/repeat-fuse
o="$b/report"
mkdir -p .cache/solo "$o"
for offset in 1800 1900 2000; do
    f=".cache/solo/$offset.json"
    if [[ ! -s $f ]]; then
        curl -fsS --retry 3 "https://datasets-server.huggingface.co/rows?dataset=OpenAssistant%2Foasst1&config=default&split=validation&offset=$offset&length=100" -o "$f"
    fi
done
node experiments/fuse_inputs.mjs "$b"
cp research/fuse/sources.json "$o/"
shasum -a 256 -c research/solo/weights.sha256
bash experiments/step_profile.sh "$b/base"
jq -sc '[.[]|select(.i>0)]' "$b"/base/{explain,edit,extract,config}/profile.jsonl > "$o/profile.json"
node experiments/build_fuse.mjs "$b/air"
bash experiments/fuse_bf.sh "$b"
node experiments/fuse_stats.mjs "$b" "$o" bf
```

Build before measuring. The first recorded BF16 block overlapped compilation and changing system load. To repeat cleanly, keep the machine idle during the runs. The two BF16 servers take turns. The second block reverses engine and prompt order. Each MAX input must round-trip through the BF16 tokenizer and agree with the token IDs echoed by MAX.

## Fixed evaluation

```bash
node experiments/fuse_search.mjs "$b" "$o" check
node experiments/fuse_search.mjs "$b" "$o" search
bash experiments/fuse_http.sh "$b" "$o"
node experiments/build_shortlist.mjs "$b/kv" catchup gated
LAB_STEP_TRACE=1 bash experiments/solo_profile.sh "$b/halt" ".cache/solo/replay-probe:$PWD/$b/kv" "$b/air" "$o/choice.json"
node experiments/fuse_tail.mjs "$b/halt" "$o"
bash experiments/step_chat.sh "$b/chats" "$b/air" "$o/choice.json" "$b/render/prompts.json" 64 .cache/step/metal
node experiments/fuse_stats.mjs "$b" "$o" q4
node experiments/fuse_search.mjs "$b" "$o" repeat
node experiments/fuse_ledger.mjs "$b" "$o"
```

To see the original failure, run the same `solo_profile.sh` command with a new output folder and `.cache/solo/replay-probe` as its second argument. Compare the `STEP_HIT` counts with the [original trace](before-halt.json). The unchanged answer alone missed the dispatch problem.

The scripts fail on an incorrect operator probe count, missing Metal pipeline, excessive logit error, inconsistent input IDs, cached request or missing order. For the recorded choice, the short HTTP check should show 72 launches each in slots 5, 7 and 10. The gated KV build is exclusive to the MTP diagnostic. Inspect any mismatches in the final comparisons before changing a default. A traced long response with zero steps after MTP shutdown gives no evidence about that path.

For this experimental library only, the seven digits of `LAB_SOLO` select the normalization launch, split gate/up, output projection plus residual, recurrent QKV, shared gate/up, direct AIR normalization and direct AIR gate/up. Zero disables the corresponding substitution. The [builder](../../experiments/build_fuse.mjs) defines the tile sizes. The identifier `0002000` uses the previous Q5_K input alone. The public launcher never selects this new library.

For a local diagnostic with the current checkout, launch the native server directly. The choice and the library must come from this same series. For a rerun use the corresponding `b` and `o` values above.

```bash
b=.cache/fuse
o=research/fuse
LAB_SOLO="$(jq -r .winner "$o/choice.json")" DYLD_LIBRARY_PATH="$PWD/$b/air" \
  .cache/native/build/bin/llama-server -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --offline --no-ui -dev MTL0 -ngl 999 -fa on \
  -c 4096 -np 1 -t 4 -tb 4 -ub 1024 --temp 0 --reasoning off --ctx-checkpoints 0 --no-cache-prompt
```

## Inspect Mojo output

With LLVM installed, run this after building the kernels to regenerate [the AIR inventory](air.tsv). Only call sites count. The compiler also emits declarations for the same functions.

```bash
{
printf 'function\tshuffle_xor\tsimd_sum\tsqrt\tfast_rsqrt\n'
for op in heads1 heads4 headsAir lanes8 lanes16 shared16 shared32 sharedAir outp1 outp2 qkv2; do
    /opt/homebrew/opt/llvm/bin/llvm-dis "$b/air/bench_ops_${op}_"*.air -o - |
        awk -v f="$op" '/call .*@air\.simd_shuffle_xor/{x++}
            /call .*@air\.simd_sum/{s++} /call .*@air\.sqrt/{q++}
            /call .*@air\.fast_rsqrt/{r++}
            END {printf "%s\t%d\t%d\t%d\t%d\n",f,x,s,q,r}'
done
} > "$o/air.tsv"
```

## Draw the figures

Use the output directory above or set `o=research/fuse` to redraw the published data.

```bash
node experiments/fuse_plot.mjs "$o" kernels q4 stages bf
for chart in kernels q4-chats stages bf-chats; do
    rsvg-convert -w 1860 "$o/$chart.svg" -o "$o/$chart.png"
done
```

The [driver patch](driver.patch) records the mirrored request order and fourth arm added to the shared runners. Earlier studies fingerprint the versions before that patch. The original three-server behavior remains the default. The public chat IDs and digest are in [sources.json](sources.json). User and assistant text stays in the ignored local cache.
