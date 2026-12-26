# Qwen4 MoE on the 32 GiB M4 MacBook Air

[Eight chats](chats.png) · [Read-ahead and disk traffic](reads.png) · [Measurements](metrics.csv) · [Streamed answers, hashes and server timings](runs.jsonl)

Blazer returned the first token sooner, decoded faster and finished sooner on all eight short chats. Four informed the predictor thresholds. The four held out from tuning are the main comparison. All eight output excerpts, emitted token IDs and both full routing trace hashes matched across engines.

| Held-out chat medians | llama.cpp | Previous Blazer | Blazer |
|---|---:|---:|---:|
| Time to first token | 10.03 s | 5.87 s | 6.08 s |
| Decode | 4.16 tok/s | 5.72 tok/s | 5.69 tok/s |
| Time for 24 tokens | 15.76 s | 9.90 s | 10.13 s |
| Peak RSS | 17.49 GiB | 6.68 GiB | 6.68 GiB |
| Peak process footprint | 6.61 GiB | 6.64 GiB | 6.64 GiB |
| Process disk reads | 3.14 GiB | 6.49 GiB | 6.26 GiB |

Compared with the mapped reference, the median first token arrived 39.4% sooner and median decode was 36.8% faster. Streaming reduced peak RSS by 61.8% while the physical footprint was nearly unchanged and per-request disk reads roughly doubled. The reference took 22.44 s to load in this block versus 3.24 s for Blazer. Load and warm-up are outside the table, including their disk activity. macOS reported elevated pressure during the reference warm-up. Every measured request stayed at the normal pressure level.

The previous Blazer already had the speed advantage over the reference. The new predictor reduced discarded payload across the holdout from 246.3 to 15.3 MiB (93.8%) and raised useful payload from 3.8 to 32.1 MiB. Both versions supplied 32.71 GiB of required expert weights over those four requests. The revised version took 2.3% longer by median total time. This is an efficiency improvement in speculative reads. The next target is compulsory data movement during prefill.

## Model and placement

[OS-Software Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/tree/a31d2884817f3a887bf3df014d9ac4106a287b18) at revision `a31d2884817f3a887bf3df014d9ac4106a287b18`, UD-Q4_K_XL. Both [SHA-256 digests](weights.sha256) matched before loading. No vision projector or speculative MTP head was enabled.

The two files total 36,239,364,384 bytes (33.75 GiB). The machine has 34,359,738,368 bytes (32 GiB) of physical RAM. The first shard contains 24.72 GB, including 21.94 GB of routed expert tensors. The second is an 11.52 GB n-gram embedding table. Only a small subset of its rows is accessed on a short prompt. This demonstrates inference on files larger than RAM, with verified expert reads. It cannot establish the speed of a model with 36 GB of dense weights.

The loader accepts secondary shards without an architecture field, checking shard number and count. For the lazy Qwen4 table, automatic placement budgets a page per row lookup, capped at the table size. This is a working-set estimate. The table can accumulate additional pages over multiple requests. A 512-token context produces a 128 MiB estimate. Automatic streaming caps microbatches at 32 tokens because larger batches bypass the host expert cache. Changing the microbatch can change numerical results. Manual settings retain their existing batch behavior.

## Method

- Apple M4, 32 GiB. The reference is the unmodified [Unsloth llama.cpp build 13146](https://github.com/unslothai/llama.cpp/commit/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a) used by this checkout. Blazer uses that same source with its native changes. This compares two configured paths, including the mapped versus parallel read strategy. Both use the same CPU-hosted experts and 6,144 MiB Metal cache. No claim about the fastest possible llama.cpp settings.
- The [harness](run.mjs) launches the server binaries directly. One Qwen engine loaded at a time, four CPU threads, Metal, flash attention, F16 KV, 512 context, 32-token prompt microbatches, one slot, greedy sampling and thinking disabled. Prompt cache and context checkpoints off. Two unrelated, pre-existing background services were left running. The OS page cache was left intact. The monitor stops the test server on critical memory pressure.
- [Eight original chat scenarios](chats.json), including two multi-turn histories and one in Spanish. Every process had a separate four-token warm-up, excluded from summaries. Each block starts with a fresh process. The engine retains expert state across the four independent requests. The answer is capped at 24 generated tokens to hold work constant. These are short excerpts and do not establish quality, long responses or long-context performance.
- Development order was pilot, previous Blazer, reference, tuned Blazer. Holdout order was tuned Blazer, previous Blazer, reference. One pass per configuration per prompt. The final predictor threshold was fixed before the holdout. Incomplete runs were discarded and restarted when a timestamp interrupted a statistics line and when the Spanish stream combined UTF-8 bytes.
- The [collector](collect.mjs) compares the input IDs, visible text, IDs actually emitted by the server, generated counts and complete host routing trace digests. The moon emoji in the Spanish reply caused the server to emit fewer token IDs than generated steps. We do not infer unobserved IDs or claim full logit parity.
- TTFT is time from sending the pretokenized local request to its first streamed token, excluding loading, templating and tokenization. Decode speed uses the server generation count minus one, divided by elapsed time between first and last token events. The [sampler](memory.cpp) polls the server process every 25 ms. Resident memory includes mapped pages. Physical footprint is macOS's separately accounted process charge. Disk bytes are deltas of `ri_diskio_bytesread`, which can reflect file cache and read-ahead. They cannot establish physical NAND traffic.

## Predicting the next layer

[Mojo](../../engine/graph.mojo) uses the [last 128 verified transitions](../../engine/expert_ahead.inc) at each layer boundary. Similar current router selections vote for what the next layer used, weighted by the cube of the number of matching experts. Candidates must be nonresident. In adaptive mode Qwen4 requires a match on at least five of eight expert IDs and at least 75% of the weighted votes. A guess never changes routing or reserves a destination. Only a matching verified miss can consume the staged bytes.

The first, looser rule raised the fraction of useful speculative bytes on the four development chats from 14.6% to 28.0% but raised waste from 217.3 to 510.9 MiB. We rejected it. The [replay](replay.py) used the pinned backend's ClassLRU simulator to screen thresholds against the first block. Its 40,033,206,272 bytes of demand payload including warm-up matched the live total. [Screen results](screen.txt) are simulations. All charts use live server requests. The tighter rule emphasizes precision over coverage. Explicit positive `--prefetch-experts` values force read-ahead and bypass this confidence gate.

## Reproduce

From the checkout root, install Mojo as described in the [main README](../../README.md). Use the Hugging Face CLI, Node.js, a C++ compiler, Python 3 and librsvg. The model stays under the ignored cache.

```bash
WITH_REFERENCE=1 ./engine/build.sh --native
d=.cache/q4moe
mkdir -p "$d"
hf download OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF \
  --revision a31d2884817f3a887bf3df014d9ac4106a287b18 \
  --include 'Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-0000?-of-00002.gguf' --local-dir "$d"
(cd "$d" && shasum -a 256 -c ../../research/qwen4-ssd/weights.sha256)
c++ -O2 research/qwen4-ssd/memory.cpp -o "$d/memory"
model="$d/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf"
./blazer serve --model "$model" --auto --memory-mib 9600 --context 512 --expert-stats --explain
```

The earlier binary was preserved before editing the predictor. To reproduce it in a separate temporary checkout, use the [reverse patch](previous.patch) on a copy of the current sources. The archived comparator only needs the server, as the harness supplies the same settings directly.

```bash
old=$(mktemp -d .cache/q4moe/source-XXXXXX)
cp -R engine mojo "$old/"
patch -p1 -d "$old" < research/qwen4-ssd/previous.patch
MOJO="$PWD/.cache/mojo/bin/mojo" "$old/engine/build.sh" --native
mkdir -p .cache/q4moe/previous
rsync -a "$old/.cache/native/build/bin/" .cache/q4moe/previous/
TRACE=1 node research/qwen4-ssd/run.mjs previous,stock 0 4 24
TRACE=1 node research/qwen4-ssd/run.mjs blazer 0 4 24
TRACE=1 node research/qwen4-ssd/run.mjs blazer,previous,stock 4 4 24
```

Use the three printed run directories in order as arguments to `node research/qwen4-ssd/collect.mjs` to regenerate the data. Running `node research/qwen4-ssd/plot.mjs` alone redraws both charts from the recorded requests. The archived development run also includes the rejected pilot.
