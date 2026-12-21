# Faster follow-ups on an M4

**Prefix reuse made the biggest difference.** Across six conversations tested twice, eight of twelve follow-ups could reuse state. On those eight, median time to the first token fell from 3.37 seconds to 0.33 seconds. The other four required a full prompt pass. This is a comparison against our own worker with caching off. Stock Uzu was tested separately on standalone requests.

```bash
./qwen mirai --chat 64
./qwen mirai --prefill "Explain why a mirror reverses left and right." 32
```

The first command keeps Mirai Qwen3.5-4B-S loaded, streams the answer and reports cache hits. Type `/reset` to clear history or `/exit` to quit. The second runs experimental layered prefill once. The previous `--reuse` mode and default command remain available. All use the pinned 4B-S weights with a budget of 1,024 tokens including history, template and reserved answer. The GUI, GGUF inference and API server are unchanged.

## When the user asks a follow-up

![First-token times for six conversations](followup.png)

Across **all twelve** follow-ups, the cached mode won 9 first-token comparisons and 10 complete eight-token requests. Median paired savings were 88.6% for first token and 77.2% for the request. The first-token interval spans −2.5% to +91.7% when resampling conversations. Six different transcripts are a small sample. The cache-hit subset won 8/8 with 90.4% median first-token savings. Each follow-up used an existing two-turn chat, an eight-token continuation, then a scripted question. The first turn has to run and populate the cache.

The two misses per pass occurred because the total prompt length changed the reference computation. The worker compares the actual token prefix and the numerical mode before restoring state. It processes the generated reply again as part of the next prompt. It keeps at most two snapshots, each about 54–71 MB of payload. [Raw follow-up pairs](followup.jsonl) · [Cache tests](sessions-final.jsonl) · [CLI hit](hit.log) · [CLI fallback and reset](chat.log)

## When the user starts a new chat

All three engines returned identical text on all 30 repeated OpenAssistant prompts at eight tokens, and again on 30 one-token probes. The two lab builds produced identical input and output token IDs. Stock's API returns text. The test used one engine at a time on the same 32 GiB MacBook Air M4.

| What we measured | New worker wins | Paired time saved | 95% interval by launch block |
|---|---:|---:|---:|
| First token vs previous `--reuse` | 19/30 | +2.45% | −2.35 to +21.05% |
| Complete HTTP request vs previous | 19/30 | +9.91% | −1.71 to +32.34% |
| First token vs stock Uzu 0.7.5 | 12/30 | −11.00% | −31.54 to +12.92% |
| Complete HTTP request vs Uzu | 25/30 | +24.15% | +19.41 to +29.87% |
| Estimated backend duration vs Uzu | 19/30 | +3.29% | −2.94 to +7.65% |

![Per-request paired savings by input length](requests.png)

**Why the HTTP win is larger.** In the [one-token probes](one.jsonl), the median time outside each backend's first-token clock was 204 ms on Uzu and 2.5 ms on our loopback adapter. On these short replies that overhead matters. The estimated Uzu backend duration uses logged TTFT plus seven intervals divided by the rounded generation rate, following the pinned [rate calculation](https://github.com/trymirai/uzu/blob/b5f88d15920063dbfc3230415877550fd22b37b2/crates/legacy/nagare/src/chat/token.rs#L519-L531). The worker reports its own elapsed time. These clocks have different boundaries. A consistent 10% inference advantage remains unproven. The [128–512-token comparison](../uzu-decode/README.md) used the earlier worker.

Median physical footprints after standalone requests were 1.583 GB for the new worker, 1.580 GB for its predecessor and 3.010 GB for stock. The lab readings exclude the Node adapter. They exclude chat snapshots too. See the [embedding allocation experiment](../uzu-embedding/README.md) for why footprint differs from resident memory.

## What to keep

The new [Mojo GPU kernel](../../experiments/trellis_prefill.mojo) processes a two-dimensional grid of token tiles and output rows per layer. The [scheduler](../../experiments/trellis.mm) splits selected small projections. These changes are opt-in since the standalone intervals include zero. For interactive use, the reason to choose `--chat` is the state reuse.

![Candidate comparisons and uncertainty](kernels.png)

The early Metal 4 result depended on the baseline. Against the same double-buffered code, it saved 12.1% per request. In a [separate alternating test](dispatch.jsonl) on the selected kernel, Metal 4 won 15/24, saved 2.74% per request (−1.83 to +8.01%) and delayed the first token by 0.69%. The command encoder, extra shared-memory bank, half reconstruction and 32-bit index experiments stay in the archive. The [tool notes](METHOD.md#what-the-tools-gave-us) cover Modular's Apple kernels, compiler inspection, Xcode and why we did not expand the CPU SME path.

## Checks and scope

- [All 744 snapshots](parity.jsonl) matched the [instrumented Uzu reference](reference.json) across eight forced trajectories. No differing FP32 recurrent or convolution values, BF16-rounded logits or greedy choices. The [trace digests](trace-hashes.json) matched the earlier study. The two longest trajectories have 128 and 512 output steps. These are correctness replays.
- [18 cache comparisons](sessions-final.jsonl) matched full-recompute tokens and 57 per-buffer fingerprints each. These include exact hits, interrupted prefixes, two named sessions, eviction, changed scale order and one-token suffixes. The [new](limits.json) and [legacy](legacy-limits.json) workers both accepted 1,022 + 2 and rejected 1,023 + 2.
- The installed CLI [remembered a name](hit.txt), reused 37 of 62 tokens and reset to zero. The [installed worker hash](installed.sha256) matches the [scored binary](binaries.sha256). A scratch rebuild reproduced every Metal library and replay binary. The independently linked worker executable had a different hash. We installed the measured worker.

[Methods and sources](METHOD.md) · [Reproduce](REPRODUCE.md) · [Paired statistics](stats.json) · [Eight-token runs](chats.jsonl) · [Process order](sessions.jsonl) · [Stock logs](server.log)
