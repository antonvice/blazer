# Qwen4 35B • Expert residency on a 32 GiB M4 Air

[Document timings](results.png) · [Prediction](prediction.png) · [Requests, counters and hashes](requests.json) · [Model scores](training.json) · [Reproduction](#reproduction)

**At the same 8 GiB expert budget, the first token arrived in 55.8 s versus 208.1 s in the previous Blazer build.** The full request fell from 217.5 to 64.3 s. These are single runs of a 4,107-token document with 48 generated tokens. This experiment compares Blazer configurations. The [earlier 30-chat llama.cpp comparison](../qwen4-long/README.md) used shorter inputs.

![Latency, decode and memory](results.png)

## What changed

1. Read the experts selected by a 512-token microbatch together. On the previous 32-token path, adjacent batches repeatedly loaded the same weights. Widening the batch and disabling the competing bulk seeder cut multi-token expert payload from 363.54 to 117.08 GiB. A 2,048-token batch moved just 33.21 GiB but took 96.9 s to start and 109.4 s to finish.
2. Give a resident expert credit for every selection within a prompt batch. At 512 tokens this cut payload again to 78.12 GiB. It reduced TTFT from 104.9 to 92.0 s and total time from 114.6 to 100.7 s. Routing records and generated IDs matched at fixed kernel shape.
3. Keep the fast Metal path available. In the pinned backend, `ggml_metal_op_mul_mat_id_use_mm` in `ggml-metal-common.cpp` requires at most 1,024 weight slots, at least 32 tokens and enough threadgroup memory. Two banks exceeded that limit at 8 GiB. [Mojo](../../engine/graph.mojo) split three banks of 1,643 / 821 / 1,643 usable slots into five of 821. TTFT fell to 55.8 s with nearly unchanged payload (78.02 GiB). This is a kernel-selection explanation based on code and measured bank sizes. We did not capture hardware counters.
4. For constrained memory, 4 GiB of expert cache gave 59.4 s TTFT, 4.43 tok/s and 4.51 GiB peak process footprint. The balanced 8 GiB run reached 5.47 tok/s at 8.51 GiB. Both produced exactly the same routing records and token IDs. Compared with unsplit 8 GiB, IDs changed. Both named httplib and nlohmann::json. The split run generated a malformed repository URL. This short retrieval check cannot establish general quality parity.

### Longer documents

The [planner](../../engine/placement.mojo) samples available memory and file read speed, budgets lazy table pages, KV, other weights and scratch, and caps the expert cache at launch. The harness used its **cache budget only**, keeping batches at 512, F16 KV, four CPU threads, one Metal device and backend fitting off. File speed can include cached data. The 8K run had less available RAM when launched.

| Input tokens | RAM available MiB | Effective budget MiB | Read sample MiB/s | Expert MiB | Banks | TTFT | Total | Decode tok/s | Peak footprint |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,107 | 17,273 | 14,336 | 2,448 | 9,664 | 3 | 91.0 s | 99.9 s | 5.29 | 9.95 GiB |
| 8,203 | 10,508 | 9,484 | 2,272 | 3,700 | 3 | 129.1 s | 140.4 s | 4.18 | 4.22 GiB |
| 16,395 | 17,297 | 14,336 | 2,330 | 6,328 | 3 | 389.1 s | 398.7 s | 4.87 | 6.99 GiB |
| 16,395 • split | same | same | same | 6,328 | 5 | 251.8 s | 261.7 s | 4.76 | 6.99 GiB |

At the same 6,328 MiB budget, splitting cut time to first token by **35.3%** and the full request by **34.4%**. All 48 generated IDs and text matched, though internal routes changed. Decode was 2.2% slower. The server's disk-read counter rose 4.9%, and multi-token payload went from 364.65 to 383.51 GiB. Faster prompt computation outweighed the extra traffic.

Each process ran a four-token warm-up before one timed request. The inputs use actual server documentation with a query at the end and room for the reply. Only one target model process was loaded at a time. TTFT runs from the loopback completion request with input IDs to the first streamed token. Loading, templating and tokenization are separate. Decode measures 47 intervals. Footprint is sampled macOS process physical footprint. RSS, process disk counters, stream IDs and answer snippets are in the request data. Payload counts expert uploads for multi-token calls, excluding file alignment, speculative waste and single-token tails. It is distinct from physical NAND traffic. The lengths differ in available memory and slot counts, so they do not isolate the cost of attention. The first suite wrapper exited with a shell error after the 16K server unloaded because the script changed during execution. All individual logs, complete replies and clean server exits were checked separately.

## Can a small network help?

![Next-batch predictions and live costs](prediction.png)

[Training](train.py) fits two independent 4 → 8 → 1 ReLU models, 49 parameters each. They compile into [Mojo SIMD operations](../../engine/cache_net.mojo). Neither requires another inference service, a GPU launch, a per-request model file or the text of a prompt as network input.

- **Expert residency.** The inputs are normalized selection count, count in the last eight tokens, moving average and a presence flag. Targets indicate whether each expert appears in the next 32-token batch. Prior stock traces of [30 scripted chats](../qwen4-long/chats.json) were split by conversation block into 20 train, five validation and five test. The 329,472 training examples are per-expert labels. The top eight scored 90.81% precision on test versus 71.26% for last-batch counts. Top-96 coverage was 69.19% versus 61.18%. On the separate 16K document at 512 tokens per batch, precision was 100% versus 99.98% and coverage 47.91% versus 47.87%. The easy guesses usually already reside in memory.
- **Predictive reads.** The [reader](../../engine/expert_ahead.inc) can stage up to eight missing next-layer candidates while current work is queued. Only a verified matching source range may populate a destination. 4.04 of 4.14 GiB of forecast prompt payload proved useful. All used forecast bytes were ready at verification across the request. This measures readiness, not GPU stall time. TTFT went from 99.9 s with neural residency alone to 102.1 s with prefetch. Total request time changed from 111.1 to 110.4 s. Frequency alone took 100.7 s. These three runs had identical routes and generated IDs. Neural residency and speculative prompt reads remain opt-in.
- **Prompt KV retention.** A separate network ranks saved states for eviction using recency, counts over eight and 32 saves, and age of the previous occurrence. A 32-entry process-local history groups saves by a hash of the first 64 tokens. Hash collisions can affect priority. The server still validates the common token prefix and adapter identity before reusing state. The model never authorizes reuse. There were 76,122 synthetic training labels. On 5,400 other generated accesses to a four-slot cache, the network hit 31.80%, frequency 31.63%, LRU 29.37%. The small difference over frequency gives little reason to pay for a transformer.
- **Live cache test.** [Twenty scripted requests](prefix.mjs) repeated ten chat histories on Granite 3.0 1B A400M Q4_K_M, with eight generated tokens each. This isolates server eviction and uses a different model from the document tests. The original FIFO policy ran first. At [8 MiB](prefix8.json) both reused 148 of 2,018 input tokens and had identical output IDs. At [16 MiB](prefix16.json) FIFO reused 594, the network 625. Summed TTFT fell from 16.84 to 15.76 s. This saved 31 prompt tokens and changed one of 20 token sequences. On the last repeated question the network restored 83 tokens and matched the first reply. FIFO reused four tokens and regenerated a different heading. The cause is unresolved. Single scripted runs with different reuse lengths cannot establish a consistent speedup. Leave the policy opt-in.

The next learning target should be milliseconds of verified GPU wait avoided per byte. Record only missing candidates, readiness, eviction cost and actual reuse across sessions. For prompt states, measure recomputation saved per MiB on diverse repeated workflows. Split by session and compare against frequency before considering a larger model.

## SSD and fused Mojo GPU experiments

- [Joining reads](../../engine/experts.patch) merged 40,399 of 121,614 scheduled pieces on verified adjacent ranges. Single-token work went from 4,407 to 4,395, including any prompt tail. Total time rose from 64.3 to 65.4 s. Routes and IDs matched. This stays off. Gate, up and down for a single expert are generally far apart in this GGUF.
- [Packed layout replay](reads.cpp) compared three parallel aligned reads from the GGUF with one contiguous record in a temporary file. [768 pairs](reads.csv) covered 256 simulated decode misses from real routes in three permutations, alternating order, uncached I/O and byte-for-byte validation. Median time fell from 927 to 867 µs. Cumulative time fell from 794 to 762 ms. This excludes packing time and storage and has no end-to-end speed claim.
- [Fused GPU prototype](direct.mojo) reads raw 144-byte Q4_K blocks, shares an activation load across gate and up, and writes only the final SwiGLU result. Eight real layer-zero experts, 4,096 rows, 2,048 input channels, deterministic synthetic activation. Both layouts matched the dequantized reference at 3.44e-7 relative L2. The previous kernel needs 160 bytes per block after packing. In [three paired runs](kernels.csv) with 96 samples per layout and threadgroup size per run, 32-thread median dispatch plus synchronization took 420 µs direct versus 405 µs repacked. Layout order alternated within each pair after 32 warm-ups. Setup and repacking were excluded. The direct path saves 10% weight storage versus that layout and stays outside the generation path.

## Checks

The linked library passed [Mojo vs training-reference checks](check.py) for logits, moving averages, residency credit and bank splitting. The SSD fixture and Granite integration checks both verified cross-request reuse. CLI routing and eight experiment unit tests passed. The separate 16K repeat also verified input and output hashes. No route equality is assumed when the Metal kernel changes.

## Reproduction

Use the [pinned two-shard model, native build, and monitor](../qwen4-ssd/README.md#reproduce) and [Granite Q4_K_M setup](../ssd/README.md#reproduce). From the checkout root, the new automatic choice applies to wide Qwen4 SSD contexts with a compatible expert count and enough room. Manual `--expert-batch 32` keeps the narrow route. Omit `--explain` to launch.

```bash
model=$(ls .cache/q4moe/Qwen4-35B*XL-00001-of-00002.gguf)
./blazer serve --model "$model" --auto --memory-mib 14336 --context 17408 --cache-type-k f16 --cache-type-v f16 --explain
```

For a fresh sweep, generate documentation inputs with [affine-long](../affine-long/inputs.py) and its pinned tokenizer. The new tests use the Qwen4 server's actual token counts. The baseline here was the preserved previous binary. The script reproduces its settings with the new binary. The adaptive plans depend on live RAM. Run on an idle Mac with substantial free disk and expect heavy SSD traffic.

```bash
d=research/qwen4-context
w=.cache/q4ctx
set -e
for group in policies budgets long banks split16; do bash "$d/run.sh" "$group"; done
for mib in 8 16; do PREFIX_MIB=$mib node "$d/prefix.mjs"; done
.cache/max/bin/python "$d/weights.py" "$(head -1 "$w/wide512.log")/blazer.trace"
c++ -O3 -fblocks -std=c++17 "$d/reads.cpp" -o "$w/reads"
"$w/reads" .cache/q4moe/Qwen4-35B*XL-00001-of-00002.gguf < "$w/reads.txt" > "$d/reads.csv"
.cache/max/bin/mojo build -I experiments --target-accelerator=apple-m4 -O3 "$d/direct.mojo" -o "$w/direct"
for i in 1 2 3; do "$w/direct" "$w" > "$w/pair$i.log"; done
python3 "$d/collect.py"
node "$d/plot.mjs"
```

Rendering needs Node and librsvg. To retrain offline, supply the six chronological stock traces from the [prior suite](../qwen4-long/run.sh) to `train.py` using a Python environment with NumPy. This regenerates the embedded weights and training report. Rebuild the native worker, then pass the first four traces to `check.py` for parity with the linked library. The [batch-size screen](screen.csv) uses [replay](screen.py), so it is only a traffic estimate. Live policies use `BLAZER_PROMPT_POLICY=0/1/2` for original, frequency and neural, `BLAZER_PROMPT_AHEAD=0..8` for additional prompt prefetch, `BLAZER_METAL_BANKS=0/1` for splitting, `BLAZER_JOIN_READS=1` for read merging and `BLAZER_PREFIX_NET=1` for prefix eviction when the server prompt cache is enabled.
