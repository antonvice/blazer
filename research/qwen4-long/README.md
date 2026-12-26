# Qwen4 35B on a 32 GiB M4 MacBook Air

[Comparison](comparison.png) · [All paired requests](pairs.png) · [Expert cache and bandwidth](experts.png) · [Summary](summary.json) · [Per-request measurements](metrics.csv) · [Raw responses and timings](runs.jsonl)

**Experimental Blazer finished at least 10% sooner on 30 of 30 requests.** Most of the advantage came from starting the reply earlier. Decode alone cleared 10% on 19 of 30, winning 28. These numbers compare two complete configurations. Earlier Blazer builds already used the SSD path. The measurements cannot credit the whole gain to the new code.

| Median per chat | llama.cpp | Blazer candidate | Change in medians |
|---|---:|---:|---:|
| First token | 19.11 s | 4.21 s | −78.0% |
| Server prompt speed | 4.56 tok/s | 21.82 tok/s | +378.3% |
| Decode | 4.82 tok/s | 5.94 tok/s | +23.2% |
| Whole reply | 50.42 s | 27.12 s | −46.2% |
| Peak resident set | 15.97 GiB | 8.47 GiB | −46.9% |
| Peak macOS physical footprint | 8.64 GiB | 8.53 GiB | −1.3% |
| Process disk reads | 8.68 GiB | 10.51 GiB | +21.2% |

The resident set includes the reference's file-backed pages. The physical charge was similar. Across all requests the processes recorded 305.2 and 370.0 GiB of disk reads respectively. Memory pressure rose above normal on 17 reference requests and two Blazer requests. On the 13 pairs that stayed at normal pressure on both sides, median first token was 18.32 vs 3.93 seconds, decode 4.92 vs 5.94 tok/s and whole reply 45.12 vs 25.14 seconds. This subset is descriptive. The OS can change pressure in response to the engine.

| Output tokens | Pairs | First token in seconds | Decode in tok/s | Whole reply in seconds |
|---|---:|---:|---:|---:|
| 128 | 21 | 18.34 → 4.07 | 4.64 → 5.99 | 44.95 → 25.12 |
| 256 | 6 | 19.31 → 4.39 | 5.15 → 5.83 | 68.22 → 48.32 |
| 512 | 3 | 25.28 → 6.94 | 4.67 → 6.17 | 134.61 → 91.05 |

Arrows go from reference to Blazer medians. The 512-token group is just three prompts. On the museum tour the reference decoded faster at 7.05 vs 6.46 tok/s. Blazer still finished in 83.05 vs 94.86 seconds, its smallest end-to-end lead at 12.5%. The other decode loss was Moving day at 6.43 vs 5.81 tok/s. Each engine won the same number of decode comparisons in either order, with 14 of 15 for Blazer in each half.

The 65–183 token prompts produced 5,760 tokens per engine. All requests reached their cap. All 30 input hashes, visible responses, 5,749 streamed token IDs per engine and all six complete routing trace hashes matched. The server coalesced 11 steps of UTF-8 output. Median server readiness took 20.51 vs 2.00 seconds across the six launches per engine. Warm-up and load are outside the table.

## What changed

The Mojo eviction experiment **stays opt-in** with `BLAZER_SSD_RESIDENCY=1`. Its actual 410.2 GiB of required expert payload matched the simulator exactly for every request. Replaying the previous rule on those same routes required 396.3 GiB. Only 11 chats benefited. The new rule increased traffic by 4.6% during prompt batches and 2.3% on single-token calls. All 30 comparison runs used the experimental rule.

The main opportunity is prompt residency. Only 60.2% of distinct batched expert lookups hit the cache, versus 94.5% for single-token calls. Required weights moved at 3.21 and 1.87 GiB per second inside upload calls, respectively. Upload calls took 171.2 s of Blazer's 1,104.1 s total. Prompt batches alone spent 67.3 s in upload calls, close to half of the 137.6 s summed wait to first token. Prefetch supplied just 0.32 GiB of 410.2 GiB and discarded 0.35 GiB. Improving the admission of experts shared by consecutive prompt batches looks more promising than expanding speculative reads.

### Isolated upload test

[Four paired development chats](upload.png) · [Measurements](upload.csv) · [Collector](upload.mjs)

The shared Metal upload stays enabled on eligible Mac buffers. With the **original** residency rule in both arms, it reduced median time spent inside batched upload calls from 1.84 to 1.13 seconds, first token from 3.15 to 2.37 seconds (−24.6%) and whole request from 25.92 to 24.01 seconds (−7.4%). All four finished sooner. This isolates the copy change on a small sample. It does not establish the size of that benefit on the 30-chat panel.

Two older chats ran staged first and two ran shared first. Both paths used the same 8 GiB expert cache, 512-token context and 128-token cap. Email ended naturally after 70 tokens. Verified text, emitted IDs, full routes, hits, misses and uploaded payload matched. An initial attempt was rejected when the shell kept the staged setting in both arms. The corrected runner sets the variable per process and the collector checks shared bytes independently. The SSD fixture with the candidate rule, Granite with the default rule, local model routing and eight unit tests passed.

## What ran

- Both engines used the [same two UD-Q4_K_XL shards](../qwen4-ssd/weights.sha256) of [Qwen4-35B-A3B-Uncensored-Heretic-v3](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/tree/a31d2884817f3a887bf3df014d9ac4106a287b18). The 36.24 GB total includes an 11.52 GB embedding table accessed on demand. The full file size exceeds installed RAM. The working set can be much smaller.
- The reference uses the unmodified [Unsloth llama.cpp 963971fd8](https://github.com/unslothai/llama.cpp/commit/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a) build 13146. Blazer uses that revision with its own streaming and cache code. Both use host experts, 8,192 MiB of Metal expert cache, no repack, mmap, 32-token microbatches, four CPU threads, one slot, 1,024 context, flash attention and F16 KV. The reference uses mapped reads. Blazer uses parallel F_NOCACHE reads and confidence-gated lookahead. This comparison includes the entire configured path. Other placements, builds and cache budgets could change the ranking.
- [30 newly written chat scenarios](chats.json) include multilingual requests, multi-turn histories and code. They were held out from tuning. They are scripted workloads. No private transcripts were used. Greedy decoding with thinking off, no prompt reuse, no forced tokens or padding. A reply can end mid-sentence at the token budget. These measurements cover short prompts and extended generation. They do not measure answer quality or long-context performance.
- Six blocks of five chats. The first block ran the reference, a separate Blazer calibration on two older chats, then Blazer. Subsequent blocks alternated which engine went first. The [runner](../qwen4-ssd/run.mjs) waits for each process to exit. Every server starts fresh and gets one excluded four-token warm-up. Its expert history persists within each block. File cache and unrelated apps stay in place. One pass per engine per chat, with shared machine state within blocks.
- Timing starts when the local client posts the already templated, tokenized input. First token is the first streamed token event. Decode divides server-generated tokens after the first by seconds between the first and last token events. Whole reply ends when the stream closes. Model load and warm-up are excluded. Some UTF-8 sequences are combined in the stream. We compare all returned IDs, visible text, generated lengths and the SHA-256 of each full routing trace. Logits were not recorded.
- The [monitor](../qwen4-ssd/memory.cpp) samples each server about every 25 ms and checks system pressure about once per second. Peak resident set includes file mappings. Physical footprint counts the process charge reported by macOS. Reads use the change in ri_diskio_bytesread and include OS caching effects. They cannot establish physical NAND bandwidth. Critical pressure stops the benchmark worker.

## Expert movement

The [screen](screen.py) used three earlier traces. A counterfactual wider batch increased combined expert payload. Counting every repeated route inside a prompt batch helped some prefill cases but increased traffic during generation. The [candidate Mojo policy](../../engine/graph.mojo) preserves all currently selected experts, prefers empty slots and scores each frequency class by (age + 8) divided by 2 raised to the class. The host halves the frequency weight every 64 tokens instead of 128. [Screen output](screen.csv) records modelled bytes, independent of live elapsed times.

The [reader](../../engine/experts.patch) waits for the router fence before workers copy aligned read results straight into disjoint, verified shared Metal slots. This avoids an intermediate Metal buffer and blit for each qualifying fragment. The aligned CPU read buffer remains. Speculation still writes only to staging. Private and mapped Metal buffers, non-Mac targets and unverified uploads retain the existing upload path.

The [replay](replay.py) starts the pinned cache simulator at each block boundary and passes in the warm-up followed by each actual route. It checks the candidate totals against the live per-request counters before estimating [previous policy bytes](residency.csv). Those estimates isolate residency from execution time. A hit counts a distinct selected expert already in cache per layer call. Multi-token calls cover prompt batches. Single-token calls include decode and a prompt remainder of one token. The upload timer includes waits for reader threads, verification and host copies. Delivered payload per second of upload time is an application rate. The aligned read count additionally covers padding and unused predictions.

## Reproduce

Use the [model, build and monitor setup](../qwen4-ssd/README.md#reproduce) through compilation of the monitor. Run from the checkout root without another Qwen server. The full experiment takes roughly an hour. Logs, model files and route traces stay under the ignored cache. Regenerating charts from the checked-in measurements only requires Node and librsvg.

```sh
node research/qwen4-long/report.mjs
```

For a new run, use Bash from the checkout root. Each launch creates a new output directory. The collectors verify request and cache accounting.

```bash
set -eo pipefail
d=research/qwen4-long
out=$(mktemp -d .cache/q4moe/long-XXXXXX)
"$d/run.sh" | tee "$out/suite.log"
dirs=$(grep '^.cache/q4moe/run-' "$out/suite.log")
node "$d/collect.mjs" $dirs
traces=$(printf '%s\n' "$dirs" | sed 's|$|/blazer.trace|')
python3 "$d/replay.py" $traces
"$d/upload.sh" | tee "$out/upload.log"
node "$d/upload.mjs" $(grep '^.cache/q4moe/run-' "$out/upload.log")
node "$d/report.mjs"
```

The capture here used separate server directories for the first block. The shell wrapper was modified while running and exited with an error after the final engine had unloaded. All twelve servers reported clean exits. The [collector](collect.mjs) verified exactly 72 rows including warm-ups, identical server arguments apart from ephemeral ports, answer parity, routing and byte counts. The revised wrapper was dry-run for all six blocks. The graphs use the measured rows. No timings were imputed.
