# Packed Mojo prefill on Apple M4

**The new path used 78% less process memory than our previous worker and won 22 of 30 complete requests against Uzu.** The paired median saving against Uzu was **3.4%**. The comparison with our own prior build was inconclusive for full responses. Keep the current default and offer `--packed` for lower memory and faster starts.

[Engine differences and priorities](DESIGN.md) · [Reproduce](REPRODUCE.md) · [Frozen protocol](protocol.md) · [Paired statistics](stats.json) · [Raw requests](chats.jsonl) · [Process lifetimes](sessions.jsonl)

```sh
bash experiments/build_trellis.sh
./qwen mirai --packed "Why does bread go stale? Give me a short explanation." 128
```

These are warm worker timings for [Mirai Qwen3.5-4B-S](../uzu/weights.sha256) on one 10-core M4, 32 GiB Mac. The one-shot command also pays for startup. This experimental path handles one greedy sequence and 1,024 combined input and output tokens. The GGUF server is separate.

![Timings, paired changes and uncertainty](overview.png)

## What the paired measurements say

Each question is its own control. Positive means less time or more tokens per second. Intervals use 10,000 paired bootstrap resamples. Individual engine medians in the chart can select different questions and even reverse the paired result.

| Packed Mojo compared with | Wins | Median change | 95% by question | 95% by launch block |
|---|---:|---:|---:|---:|
| Previous build, full HTTP request | 18/30 | +3.1% | −0.4 to +6.5% | −0.3 to +8.2% |
| Previous build, backend first token | 28/30 | +38.0% | +31.6 to +45.4% | +33.6 to +45.4% |
| Previous build, one-token HTTP | 28/30 | +29.3% | +23.9 to +33.6% | +23.6 to +33.6% |
| Previous build, decode estimate | 14/30 | −0.8% | −3.3 to +4.0% | −2.7 to +6.5% |
| Uzu 0.7.5, full HTTP request | 22/30 | +3.4% | +1.2 to +5.6% | +2.2 to +5.6% |
| Uzu, equal reported output lengths | 20/27 | +3.1% | +0.4 to +6.4% | +2.0 to +6.4% |
| Uzu, byte-identical replies | 20/26 | +3.4% | +1.3 to +5.6% | +2.0 to +5.6% |
| Uzu, backend first token | 10/30 | −13.4% | −31.0 to +1.3% | −34.2 to +0.8% |
| Uzu, one-token HTTP | 23/30 | +25.2% | +11.9 to +35.9% | +10.4 to +36.0% |
| Uzu, decode estimate | 21/30 | +4.0% | +1.3 to +7.4% | +2.9 to +7.0% |

By output cap, full request savings against Uzu were 3.2% at 128 tokens (8 wins), 3.2% at 256 (7 wins) and 3.5% at 512 (7 wins). Against our previous build they fell from 7.7% to 4.3% to 0.6%. Each group has only ten questions. Across all 30, packed requests took 564.3 seconds, previous requests 572.0 seconds and stock requests 579.0 seconds. These totals weight longer replies more heavily.

## Two clocks explain the first-token puzzle

The worker starts its timer before tokenization and ends it when the greedy winner is available. Uzu [prepares input before its clock starts](https://github.com/trymirai/uzu/blob/b5f88d15920063dbfc3230415877550fd22b37b2/crates/legacy/nagare/src/chat/token.rs#L128-L141) and [logs hundredths of a second](https://github.com/trymirai/uzu/blob/b5f88d15920063dbfc3230415877550fd22b37b2/crates/legacy/cli/src/server/request_log.rs#L51-L53). Its backend won 20 of 30 starts. Our packed path was faster to return a separate [complete one-token HTTP response](one.jsonl) on 23 of 30. The median gap between HTTP completion and the backend timing **on those probes** was 202 ms for Uzu and 2.4 ms for packed Mojo. This difference includes work outside the timer. We cannot attribute it all to a particular kernel or to HTTP. Neither measurement is streamed time to first visible text.

Our common decode estimate divides output count minus one by HTTP duration minus backend first-token time. That charges work outside the backend clock to decode. As a sensitivity check, use [Uzu’s own first-to-last-token rate](https://github.com/trymirai/uzu/blob/b5f88d15920063dbfc3230415877550fd22b37b2/crates/legacy/nagare/src/chat/token.rs#L470-L475) from the [stock logs](server.log). Its median rises from 15.23 to 15.60 tok/s. Packed Mojo’s paired lead shrinks to **2.9%** (95% interval −0.1% to +5.7%). Comparing our full HTTP request against the approximate stock interval through its last token gives +1.9% (−0.4% to +4.5%). Those estimates use rounded rates. The clearest evidence is a small full-request win with these specific serving paths.

## Where the time went

![Prompt and decode work shares](budget.png)

Packed prefill saved 9.46 seconds in total before the first token versus our prior worker. The rest of those requests cost 1.74 seconds more. Against Uzu, we spent 3.02 seconds more reaching the first token and saved 17.78 seconds afterward. Cutting the current first-token wait in half would save only 1.6% of total time on this mix if everything else held fixed.

**Next priority for throughput is the packed feed-forward path.** The gate/up and down projections together accounted for 45.9% of measured decode stage time and 54.9% at 24 prompt tokens. Test output layout and activation reuse across those operations. For faster starts, test token tile selection at 17 and 33 and batch multiple tiles per layer. For a chat product, measure prompt reuse on follow-up turns. The [source comparison](DESIGN.md) explains the trade-offs.

![Process memory, startup and stage timings](stages.png)

### What changed

- The [Mojo GPU prefill kernel](../../experiments/trellis_prefill.mojo) unpacks each 16-element window directly into shared memory using the [same decoder](../../experiments/qtip.mojo) as generation. Four SIMD groups share 64 output rows and 16, 32 or 64 token positions. The kernel stages half-precision data and accumulates in FP32. It covers all four tape-2 formats in this checkpoint.
- The worker removed 4.20 GB of expanded weights and the extra 1.27 GB embedding allocation. Metal allocation fell from 6.87 to 1.40 GB. Median physical footprint fell from 7.05 to 1.58 GB. Uzu used 3.00 GB. Resident size was 2.88 GB for packed Mojo and 2.92 GB for Uzu. The original mapped file can stay resident. See [memory accounting](DESIGN.md#what-the-memory-numbers-mean).
- The [rotation kernel](../../experiments/trellis_rotate.h) batches columns and replaces repeated shared-memory exchanges with SIMD shuffles and register butterflies. Its 24-token median dropped from 8.10 to 3.57 ms in separate instrumented runs. Whole-profile totals varied, so we have no isolated end-to-end claim for rotation.
- The [AIR inspection](air.tsv) of the 32-token, width-four, six-bit entry found 96 static stack allocations in the first kernel and zero in the revised one. Direct pair writes in the MMA helper and the new tile geometry both changed. AIR is compiler output before the final Apple pass. It cannot establish register spills or measured bandwidth.

### Experiments we left out

A [split-K sweep](k.jsonl) over 16, 24, 32, 48 and 64 tokens tried 2, 4 and 8 reductions against unsplit projections, forward and reverse. At 24 tokens the medians were 253, 305 and 259 ms against 227 ms unsplit. At 64, splitting twice saved 15 ms. A single split factor for the whole network was unreliable.

A [recurrent state variant](register.patch) held eight float4 fragments per lane across a tile. The [control](wide-compare.jsonl) and [variant](reg-compare.jsonl) measured 10.75 and 11.06 ms at 24 tokens, 14.25 and 14.91 ms at 32. The [control](wide-requests.jsonl) and [variant](reg-requests.jsonl) short requests had a small mixed gain, without a corresponding reduction in the targeted work. We left this variant out of the holdout.

Screen files use historical labels. [Prior](prior.jsonl) used expanded prompt weights. [Packed](packed.jsonl) was the first 32-row kernel. [Alt](alt.jsonl) used wider rows. [New](new.jsonl) included the recurrent experiment. [Split](split.jsonl) tested the revised rotation with no split-K. Screens reused known questions. The [timed configuration](config.json) and [binary manifest](binaries.sha256) identify the scored run.

## Controlled prompt lengths

![One-token wall time by input length](lengths/latency.png)

The independent [length sweep](lengths/stats.json) made 156 requests over 13 lengths, three engines and four observations per combination. It used the same short instruction and a repeated word, in ascending and descending order. The packed path rose from 151 to 261 ms going from 16 to 17 tokens, then 236 to 390 ms going from 32 to 33. That is consistent with padding to the next tile. The 64-to-65 transition did not show the same penalty here. These probes diagnose shape effects and do not estimate natural chat quality.

## Every human question

![All 30 questions sorted by output cap and prompt length](pairs.png)

- The [manifest](sources.json) pins reviewed OpenAssistant validation roots across nine languages. Input lengths were 14–503 tokens. IDs and text hashes were excluded against previous trial manifests. Freshness means new to our tests. The model’s training mix is unknown.
- Each of the six engine orders covered five questions. We launched 36 processes for the primary set and three for the reserve. Each exited before the next launch. We ran one eight-token warm-up per launch, then full requests and separate one-token probes. No prefix hits appeared in any of 75 stock log entries. File caches remained warm. Both lab workers used the same loopback HTTP adapter. Stock used its own server.
- Background load varied during the run. The median change favored packed Mojo in 10 of 12 blocks against stock. Omitting any single block left the paired median at +3.0% to +3.8%. Against the previous build 7 of 12 blocks favored packed. One observation per engine per question limits conclusions about repeatability.
- All 30 output token sequences matched the previous worker. Stock text matched exactly on 26, with only trailing whitespace differing on the other four. All one-token response hashes matched. Stock reported one extra output token on each of three early stops. Totals were 8,592 tokens for each lab arm and 8,595 for Uzu. All early stops remain in the primary set. In the secondary set, reserve 1968 replaced 1079 to require at least 128 tokens per engine. Packed won 21/30 versus Uzu with +3.0% median time saved.
- Separately, [forced replay](parity.jsonl) matched the [instrumented reference](reference.json) at all 744 checkpoints on eight known prompts. All 736 consumed decisions matched. Zero numeric differences across 9,361,686,528 FP32 recurrent values, 438,829,056 FP32 convolution values and 184,750,080 BF16 logits. This checks the recorded trajectories through 512 forced tokens. The 30 fresh chats have output comparisons only.

## Installation checks

The [installed build](installed.sha256) separates the legacy and packed rotation kernels. Its [packed CLI](cli.txt) and [default CLI](default.txt) both answered the Paris check. It reproduced all 744 replay records byte for byte and matched the [30 prompt-ID and first-token checks](installed-one.json). The [packed](limits.json) and [legacy](legacy.json) tests accepted 1,022 prompt tokens plus two generated tokens, rejected 1,023 plus two, and produced the same fresh response after a long request. Packed 32- and 64-token batching also agreed at input lengths 1, 16, 17, 32, 33, 63, 64 and 65. The full timings belong to the [frozen worker](binaries.sha256). The final CLI packaging was verified separately.
