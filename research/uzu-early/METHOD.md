# Isolating one-layer GPU submission

## The single change

In the [M4 worker](../../experiments/trellis.mm) the host ordinarily encodes the entire network before submitting a Metal command buffer. With `LAB_SUBMIT_AFTER=1` the encoder finishes after the first transformer block and commits that buffer to the ordered queue. The CPU immediately encodes the remaining 31 layers, final normalization, full vocabulary projection and token selection. The second buffer follows the first on the same queue. There is one host wait at the end. Both command buffers are checked for errors.

The optimization applies only to single-token GPU steps after prompt processing, with tensor tracing disabled. The worker checks the absolute token position so a one-token prompt or the last token of a prefill chunk does not trigger the split. A token generated from prefill is already available before the first decode step. A 128-token reply reaching the cap therefore needs 127 split steps. A natural stop takes an additional step to predict the stop ID. The [runner](../../experiments/trellis_isolated.mjs) verifies the observed count, boundary and projection mode on each candidate request, including warm-ups and one-token probes.

The control is the previous installed executable with no scheduling override. The candidate uses the same [Mojo projection kernels](../../experiments/trellis_rows.mojo), original launch sizes and existing fused gate/up. Both use layered prefill, row mask 15 and FFN plan 7. Neither uses the experimental scan or the `LAB_FAST_DECODE` projection set. We checked [all 128 Mojo library hashes](../uzu-pulse/libraries.sha256) against the previous build. No GPU library or weight change was required.

## What was measured

The [protocol](protocol.md) fixes the 30 human questions, thresholds and resampling plan. The [input script](inputs.mjs) checks review status, message ID, trimmed text hash and previous input manifests. These questions are new to this benchmark series within that check. We do not know the model's training set. Reply caps use different questions, so comparisons between caps are descriptive. All runs were local, with network calls only to loopback for capture and timing. This tests a single M4 and one Mirai Qwen3.5-4B-S conversion.

We separately check the [forced trajectory replay](parity.jsonl), [cache behavior](cache-tests.jsonl), [context boundary](limits.json) and [scheduler edge cases](edges.jsonl). The instrumented Uzu reference generates the eight trajectories. The stock vendor executable supplies the measured times. Each dry run, worker, or server exits before another engine loads. The [session log](sessions.jsonl) records process IDs, launch times, exits, and memory readings. The [scoring code](../../experiments/trellis_isolated_stats.mjs) verifies the ordering before computing paired changes.

The primary comparison uses the elapsed time of a complete blocking HTTP request. Stock uses its own HTTP stack. Both lab workers use the same thin Node adapter. The [one-token requests](one.jsonl) measure how long the server takes to finish a request after the first-token clock. The lab's internal first-token time starts before tokenization. Uzu supplies a rounded first-token time and decode rate. For a separate sensitivity check we estimate Uzu's backend duration as its first-token time plus (reported output tokens − 1) divided by its logged rate, following the [previous source check](../uzu-lanes/METHOD.md#long-chat-comparison). The stock API exposes text and counts, without generated IDs. The lab log supplies hashes of input and output token IDs. These are warm runs. Startup and the first warm-up are excluded.

## Buffer timings

The lab records GPU time from the start of the first command buffer to the end of the last on each step. We subtract the logged inter-buffer gap when calculating the sum of individual buffer durations. Time outside buffers equals worker duration minus that sum. It includes CPU work, the gap, tokenization and host synchronization. It is not a direct measurement of idle time or CPU utilization. Divide by the number of returned tokens to compare different lengths. Across an HTTP request the following accounting identity holds.

```text
HTTP duration = summed GPU buffer durations + worker time outside buffers + adapter remainder
```

The [analysis](analyze.mjs) validates this identity on the aggregate differences. The medians of separate components need not add to the median of their sum. Per-request physical footprint samples exclude the lab's Node adapter. They do not measure peak unified memory or DRAM traffic.

### How much can submission alone save?

As an exploratory calculation, keep the old worker’s GPU buffer times and HTTP adapter overhead, then subtract **all** time outside buffers within the worker. This even removes tokenization and the final wait. We compare this optimistic duration to the same Uzu request and compute the remaining time needed to reach 10% for each miss, divided by the returned token count. Real scheduling can also change buffer durations, so this calculation describes one fixed-GPU scenario. It is excluded from the decision rules.

## Same-binary experiment

The [development runner](schedule.mjs) tests the rebuilt executable under three schedules. With 0 the host submits after all layers. With 1 or 2 the first buffer contains that many transformer layers. The six previously used questions are independent from the holdout. We use all six launch orders, reverse question order in alternate blocks, warm each worker, and compare hashes across 32-token replies. Each launch uses a fresh process. The resulting 36 observations per schedule repeat six questions. They help distinguish a scheduling change from an executable change and do not count as additional fresh chats.
